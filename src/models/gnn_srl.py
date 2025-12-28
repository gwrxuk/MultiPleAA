"""
GNN-based State Representation Learning Module

Implements the graph-based SRL for security selection and allocation.
Uses GAT for simple graphs and HypergraphConv for hypergraphs.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATConv
from torch_geometric.data import Data, Batch
import numpy as np
from typing import Dict, List, Tuple, Optional
from scipy.spatial.distance import pdist, squareform
from sklearn.neighbors import NearestNeighbors
import logging

logger = logging.getLogger(__name__)


class GraphConstructor:
    """
    Constructs simple graphs and hypergraphs from time series data.
    Uses Multi-dimensional Dynamic Time Warping for distance calculation.
    """
    
    def __init__(
        self,
        edge_filter_ratio: float = 20,
        edge_filter_ratio_small: float = 40,
        k_neighbors: int = 5,
        large_threshold: int = 50
    ):
        """
        Initialize graph constructor.
        
        Args:
            edge_filter_ratio: Percentage of edges to keep (ξ%) for large asset classes
            edge_filter_ratio_small: Percentage of edges for small asset classes
            k_neighbors: K for K-nearest neighbor hyperedge construction
            large_threshold: Threshold for "large" asset class
        """
        self.edge_filter_ratio = edge_filter_ratio
        self.edge_filter_ratio_small = edge_filter_ratio_small
        self.k_neighbors = k_neighbors
        self.large_threshold = large_threshold
        
    def compute_distance_matrix(
        self,
        features: np.ndarray
    ) -> np.ndarray:
        """
        Compute pairwise distances using DTW approximation.
        
        Args:
            features: Shape (num_securities, window_size, num_features)
            
        Returns:
            Distance matrix of shape (num_securities, num_securities)
        """
        num_securities = features.shape[0]
        
        # Flatten temporal features for distance computation
        flattened = features.reshape(num_securities, -1)
        
        # Use Euclidean distance as DTW approximation for efficiency
        distances = squareform(pdist(flattened, metric='euclidean'))
        
        return distances
    
    def construct_simple_graph(
        self,
        distance_matrix: np.ndarray,
        num_securities: int
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Construct simple graph by filtering edges based on distance.
        
        Args:
            distance_matrix: Pairwise distances
            num_securities: Number of securities
            
        Returns:
            Tuple of (edge_index, edge_weight)
        """
        # Determine edge filter ratio based on number of securities
        ratio = self.edge_filter_ratio if num_securities > self.large_threshold else self.edge_filter_ratio_small
        
        # Get upper triangle indices
        triu_indices = np.triu_indices(num_securities, k=1)
        distances = distance_matrix[triu_indices]
        
        # Calculate threshold for edge filtering
        num_edges_to_keep = int(len(distances) * ratio / 100)
        threshold = np.sort(distances)[num_edges_to_keep]
        
        # Create edges
        edges = []
        weights = []
        
        for i in range(num_securities):
            for j in range(i + 1, num_securities):
                if distance_matrix[i, j] <= threshold:
                    # Add bidirectional edges
                    edges.extend([[i, j], [j, i]])
                    weight = 1.0 / (1.0 + distance_matrix[i, j])
                    weights.extend([weight, weight])
                    
        edge_index = torch.tensor(edges, dtype=torch.long).t().contiguous()
        edge_weight = torch.tensor(weights, dtype=torch.float32)
        
        return edge_index, edge_weight
    
    def construct_hypergraph(
        self,
        distance_matrix: np.ndarray,
        num_securities: int
    ) -> torch.Tensor:
        """
        Construct hypergraph using K-nearest neighbors.
        
        Args:
            distance_matrix: Pairwise distances
            num_securities: Number of securities
            
        Returns:
            Hyperedge incidence matrix of shape (num_securities, num_hyperedges)
        """
        k = min(self.k_neighbors, num_securities - 1)
        
        # Use KNN to find nearest neighbors
        knn = NearestNeighbors(n_neighbors=k + 1, metric='precomputed')
        knn.fit(distance_matrix)
        
        _, indices = knn.kneighbors(distance_matrix)
        
        # Create incidence matrix
        # Each security forms a hyperedge with its K nearest neighbors
        incidence = torch.zeros((num_securities, num_securities), dtype=torch.float32)
        
        for i in range(num_securities):
            neighbors = indices[i]  # includes self
            incidence[neighbors, i] = 1.0
            
        return incidence
    
    def build_graphs(
        self,
        features: np.ndarray
    ) -> Dict[str, torch.Tensor]:
        """
        Build both simple graph and hypergraph.
        
        Args:
            features: Shape (num_securities, window_size, num_features)
            
        Returns:
            Dictionary with graph components
        """
        num_securities = features.shape[0]
        
        # Compute distance matrix
        distance_matrix = self.compute_distance_matrix(features)
        
        # Build simple graph
        edge_index, edge_weight = self.construct_simple_graph(distance_matrix, num_securities)
        
        # Build hypergraph
        hyperedge_incidence = self.construct_hypergraph(distance_matrix, num_securities)
        
        return {
            'edge_index': edge_index,
            'edge_weight': edge_weight,
            'hyperedge_incidence': hyperedge_incidence,
            'num_nodes': num_securities
        }


class TemporalEncoder(nn.Module):
    """
    Temporal encoder using GRU for capturing time series dependencies.
    """
    
    def __init__(
        self,
        input_dim: int = 5,
        hidden_dim: int = 64,
        num_layers: int = 1,
        dropout: float = 0.1
    ):
        super().__init__()
        
        self.gru = nn.GRU(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0
        )
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Encode temporal features.
        
        Args:
            x: Shape (batch_size, seq_len, input_dim)
            
        Returns:
            Hidden state of shape (batch_size, hidden_dim)
        """
        _, hidden = self.gru(x)
        return hidden[-1]  # Last layer hidden state


class SimpleGraphEncoder(nn.Module):
    """
    Graph Attention Network for simple graphs.
    """
    
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        output_dim: int,
        num_layers: int = 2,
        num_heads: int = 4,
        dropout: float = 0.1
    ):
        super().__init__()
        
        self.layers = nn.ModuleList()
        
        # First layer
        self.layers.append(
            GATConv(input_dim, hidden_dim // num_heads, heads=num_heads, dropout=dropout)
        )
        
        # Middle layers
        for _ in range(num_layers - 2):
            self.layers.append(
                GATConv(hidden_dim, hidden_dim // num_heads, heads=num_heads, dropout=dropout)
            )
            
        # Output layer
        if num_layers > 1:
            self.layers.append(
                GATConv(hidden_dim, output_dim, heads=1, concat=False, dropout=dropout)
            )
        else:
            self.layers.append(
                GATConv(input_dim, output_dim, heads=1, concat=False, dropout=dropout)
            )
            
        self.dropout = nn.Dropout(dropout)
        
    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_weight: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Forward pass through GAT layers.
        
        Args:
            x: Node features (num_nodes, input_dim)
            edge_index: Edge indices (2, num_edges)
            edge_weight: Optional edge weights
            
        Returns:
            Node embeddings (num_nodes, output_dim)
        """
        for i, layer in enumerate(self.layers[:-1]):
            x = layer(x, edge_index)
            x = F.leaky_relu(x)
            x = self.dropout(x)
            
        x = self.layers[-1](x, edge_index)
        return x


class HypergraphEncoder(nn.Module):
    """
    Hypergraph Convolution with attention mechanism.
    """
    
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        output_dim: int,
        num_layers: int = 2,
        num_heads: int = 4,
        dropout: float = 0.1
    ):
        super().__init__()
        
        self.num_layers = num_layers
        self.num_heads = num_heads
        
        # Node to hyperedge transformation
        self.node_to_edge = nn.ModuleList()
        # Hyperedge to node transformation
        self.edge_to_node = nn.ModuleList()
        
        dims = [input_dim] + [hidden_dim] * (num_layers - 1) + [output_dim]
        
        for i in range(num_layers):
            self.node_to_edge.append(
                nn.Linear(dims[i], dims[i + 1])
            )
            self.edge_to_node.append(
                nn.Linear(dims[i + 1], dims[i + 1])
            )
            
        self.dropout = nn.Dropout(dropout)
        
    def forward(
        self,
        x: torch.Tensor,
        incidence: torch.Tensor
    ) -> torch.Tensor:
        """
        Forward pass through hypergraph convolution.
        
        Args:
            x: Node features (num_nodes, input_dim)
            incidence: Hyperedge incidence matrix (num_nodes, num_hyperedges)
            
        Returns:
            Node embeddings (num_nodes, output_dim)
        """
        for i in range(self.num_layers):
            # Node to hyperedge aggregation
            edge_features = torch.mm(incidence.t(), x)
            edge_features = self.node_to_edge[i](edge_features)
            edge_features = F.leaky_relu(edge_features)
            
            # Hyperedge to node aggregation
            x = torch.mm(incidence, edge_features)
            x = self.edge_to_node[i](x)
            
            if i < self.num_layers - 1:
                x = F.leaky_relu(x)
                x = self.dropout(x)
                
        return x


class RankingHead(nn.Module):
    """
    Ranking prediction head for security selection.
    """
    
    def __init__(self, input_dim: int, hidden_dim: int = 64):
        super().__init__()
        
        self.fc = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LeakyReLU(),
            nn.Linear(hidden_dim, 1)
        )
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Predict ranking scores.
        
        Args:
            x: Node embeddings (num_nodes, input_dim)
            
        Returns:
            Ranking scores (num_nodes,)
        """
        return self.fc(x).squeeze(-1)


class GNNBasedSRL(nn.Module):
    """
    GNN-based State Representation Learning.
    
    Combines:
    - Temporal encoding (GRU)
    - Simple graph encoding (GAT)
    - Hypergraph encoding (HConv)
    - Ranking prediction
    
    Supports both non-continual and continual learning modes.
    """
    
    def __init__(
        self,
        input_dim: int = 5,
        hidden_dim: int = 64,
        output_dim: int = 32,
        gru_layers: int = 1,
        gat_layers: int = 2,
        hconv_layers: int = 2,
        num_heads: int = 4,
        dropout: float = 0.1,
        ewc_lambda: float = 1000
    ):
        """
        Initialize GNN-based SRL.
        
        Args:
            input_dim: Input feature dimension (5 for OHLCV)
            hidden_dim: Hidden dimension
            output_dim: Output state dimension
            gru_layers: Number of GRU layers
            gat_layers: Number of GAT layers
            hconv_layers: Number of hypergraph conv layers
            num_heads: Number of attention heads
            dropout: Dropout rate
            ewc_lambda: EWC regularization weight
        """
        super().__init__()
        
        # Temporal encoder
        self.temporal_encoder = TemporalEncoder(
            input_dim, hidden_dim, gru_layers, dropout
        )
        
        # Simple graph encoder
        self.sg_encoder = SimpleGraphEncoder(
            hidden_dim, hidden_dim, output_dim, gat_layers, num_heads, dropout
        )
        
        # Hypergraph encoder
        self.hg_encoder = HypergraphEncoder(
            hidden_dim, hidden_dim, output_dim, hconv_layers, num_heads, dropout
        )
        
        # Ranking heads
        self.sg_ranking = RankingHead(output_dim, hidden_dim)
        self.hg_ranking = RankingHead(output_dim, hidden_dim)
        
        # EWC parameters
        self.ewc_lambda = ewc_lambda
        self.fisher_information: Optional[Dict[str, torch.Tensor]] = None
        self.optimal_params: Optional[Dict[str, torch.Tensor]] = None
        
        # Graph constructor
        self.graph_constructor = GraphConstructor()
        
    def forward(
        self,
        x: torch.Tensor,
        graph_data: Optional[Dict] = None
    ) -> Dict[str, torch.Tensor]:
        """
        Forward pass.
        
        Args:
            x: Input features (num_securities, window_size, input_dim)
            graph_data: Pre-computed graph data (optional)
            
        Returns:
            Dictionary with states and ranking scores
        """
        num_securities = x.shape[0]
        
        # Temporal encoding
        temporal_features = self.temporal_encoder(x)  # (num_securities, hidden_dim)
        
        # Build graphs if not provided
        if graph_data is None:
            graph_data = self.graph_constructor.build_graphs(x.detach().cpu().numpy())
            
        edge_index = graph_data['edge_index'].to(x.device)
        edge_weight = graph_data['edge_weight'].to(x.device)
        hyperedge_incidence = graph_data['hyperedge_incidence'].to(x.device)
        
        # Simple graph encoding
        sg_embeddings = self.sg_encoder(temporal_features, edge_index, edge_weight)
        sg_rankings = self.sg_ranking(sg_embeddings)
        
        # Hypergraph encoding
        hg_embeddings = self.hg_encoder(temporal_features, hyperedge_incidence)
        hg_rankings = self.hg_ranking(hg_embeddings)
        
        # Aggregate rankings
        avg_rankings = (sg_rankings + hg_rankings) / 2
        
        # State is the average ranking scores
        state = avg_rankings
        
        return {
            'state': state,
            'sg_rankings': sg_rankings,
            'hg_rankings': hg_rankings,
            'avg_rankings': avg_rankings,
            'sg_embeddings': sg_embeddings,
            'hg_embeddings': hg_embeddings
        }
    
    def select_securities(
        self,
        rankings: Dict[str, torch.Tensor],
        top_k_sg: int = 5,
        top_k_hg: int = 5,
        top_k_a: int = 5
    ) -> torch.Tensor:
        """
        Select securities based on ranking scores (Algorithm 1).
        
        Args:
            rankings: Dictionary with sg_rankings and hg_rankings
            top_k_sg: Top K for simple graph
            top_k_hg: Top K for hypergraph
            top_k_a: Minimum number of selected securities
            
        Returns:
            Indices of selected securities
        """
        sg_rankings = rankings['sg_rankings']
        hg_rankings = rankings['hg_rankings']
        avg_rankings = rankings['avg_rankings']
        
        # Get top-K from each graph type
        _, sg_top_k = torch.topk(sg_rankings, min(top_k_sg, len(sg_rankings)))
        _, hg_top_k = torch.topk(hg_rankings, min(top_k_hg, len(hg_rankings)))
        
        # Compute intersection
        sg_set = set(sg_top_k.tolist())
        hg_set = set(hg_top_k.tolist())
        intersection = sg_set.intersection(hg_set)
        
        if len(intersection) >= top_k_a:
            selected = torch.tensor(list(intersection), device=sg_rankings.device)
        else:
            # Fall back to top-K from average rankings
            _, selected = torch.topk(avg_rankings, min(top_k_a, len(avg_rankings)))
            
        return selected
    
    def compute_ranking_loss(
        self,
        rankings: torch.Tensor,
        returns: torch.Tensor,
        margin: float = 0.1
    ) -> torch.Tensor:
        """
        Compute pairwise ranking loss.
        
        Args:
            rankings: Predicted ranking scores
            returns: Actual returns
            margin: Margin for ranking loss
            
        Returns:
            Ranking loss
        """
        num_securities = len(rankings)
        loss = 0.0
        count = 0
        
        for i in range(num_securities):
            for j in range(i + 1, num_securities):
                if returns[i] > returns[j]:
                    # i should rank higher than j
                    loss += F.relu(margin - rankings[i] + rankings[j])
                elif returns[j] > returns[i]:
                    loss += F.relu(margin - rankings[j] + rankings[i])
                count += 1
                
        return loss / max(count, 1)
    
    def compute_ewc_loss(self) -> torch.Tensor:
        """
        Compute Elastic Weight Consolidation loss.
        
        Returns:
            EWC regularization loss
        """
        if self.fisher_information is None or self.optimal_params is None:
            return torch.tensor(0.0)
            
        loss = 0.0
        for name, param in self.named_parameters():
            if name in self.fisher_information:
                fisher = self.fisher_information[name]
                optimal = self.optimal_params[name]
                loss += (fisher * (param - optimal).pow(2)).sum()
                
        return self.ewc_lambda / 2 * loss
    
    def update_ewc_params(self, data_loader):
        """
        Update Fisher information and optimal parameters.
        
        Args:
            data_loader: DataLoader for computing Fisher information
        """
        self.optimal_params = {
            name: param.clone().detach()
            for name, param in self.named_parameters()
        }
        
        # Initialize Fisher information
        self.fisher_information = {
            name: torch.zeros_like(param)
            for name, param in self.named_parameters()
        }
        
        # Compute Fisher information (simplified)
        self.eval()
        for batch in data_loader:
            output = self.forward(batch)
            loss = output['avg_rankings'].sum()
            loss.backward()
            
            for name, param in self.named_parameters():
                if param.grad is not None:
                    self.fisher_information[name] += param.grad.pow(2)
                    
        # Normalize
        for name in self.fisher_information:
            self.fisher_information[name] /= len(data_loader)

