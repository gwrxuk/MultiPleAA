"""
RNN-based State Representation Learning Module

Captures changes in interest rates from treasury securities with various maturities.
Used for inter-asset RL to determine asset allocation.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Optional
import logging

logger = logging.getLogger(__name__)


class RNNBasedSRL(nn.Module):
    """
    RNN-based State Representation Learning for treasuries.
    
    Captures temporal dependencies from treasury ETFs with various maturities
    to learn interest rate changes that affect asset allocation decisions.
    
    Treasury ETFs by maturity:
    - BIL: 1-3 month T-bills
    - SGOV: 0-3 month T-bills
    - SHY: 1-3 year Treasury bonds
    - VGIT: 3-10 year Treasury bonds
    - IEF: 7-10 year Treasury bonds
    - TLT: 20+ year Treasury bonds
    """
    
    def __init__(
        self,
        input_dim: int = 5,
        hidden_dim: int = 64,
        output_dim: int = 32,
        num_securities: int = 6,  # Number of treasury ETFs
        num_layers: int = 1,
        dropout: float = 0.1,
        ewc_lambda: float = 1000
    ):
        """
        Initialize RNN-based SRL.
        
        Args:
            input_dim: Input feature dimension (5 for OHLCV)
            hidden_dim: GRU hidden dimension
            output_dim: Output state dimension
            num_securities: Number of treasury securities
            num_layers: Number of GRU layers
            dropout: Dropout rate
            ewc_lambda: EWC regularization weight
        """
        super().__init__()
        
        self.num_securities = num_securities
        self.hidden_dim = hidden_dim
        self.output_dim = output_dim
        self.ewc_lambda = ewc_lambda
        
        # Individual GRU for each treasury security
        self.gru = nn.GRU(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0
        )
        
        # Aggregation layer - combines all treasury representations
        self.aggregator = nn.Linear(hidden_dim * num_securities, hidden_dim)
        
        # Output layer
        self.output_layer = nn.Sequential(
            nn.Linear(hidden_dim, output_dim),
            nn.LeakyReLU()
        )
        
        # EWC parameters
        self.fisher_information: Optional[Dict[str, torch.Tensor]] = None
        self.optimal_params: Optional[Dict[str, torch.Tensor]] = None
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.
        
        Args:
            x: Treasury features of shape (num_securities, window_size, input_dim)
               or (batch_size, num_securities, window_size, input_dim)
               
        Returns:
            State representation of shape (output_dim,) or (batch_size, output_dim)
        """
        # Handle both batched and non-batched inputs
        if x.dim() == 3:
            # (num_securities, window_size, input_dim) -> add batch dim
            x = x.unsqueeze(0)
            squeeze_output = True
        else:
            squeeze_output = False
            
        batch_size = x.shape[0]
        
        # Process each treasury security
        treasury_embeddings = []
        
        for i in range(min(x.shape[1], self.num_securities)):
            # (batch_size, window_size, input_dim)
            security_data = x[:, i]
            
            # GRU encoding
            _, hidden = self.gru(security_data)
            treasury_embeddings.append(hidden[-1])  # (batch_size, hidden_dim)
            
        # Pad if fewer securities
        while len(treasury_embeddings) < self.num_securities:
            treasury_embeddings.append(
                torch.zeros(batch_size, self.hidden_dim, device=x.device)
            )
            
        # Concatenate all treasury embeddings
        combined = torch.cat(treasury_embeddings, dim=-1)  # (batch_size, hidden_dim * num_securities)
        
        # Aggregate
        aggregated = F.leaky_relu(self.aggregator(combined))
        
        # Output
        output = self.output_layer(aggregated)
        
        if squeeze_output:
            output = output.squeeze(0)
            
        return output
    
    def compute_ewc_loss(self) -> torch.Tensor:
        """
        Compute Elastic Weight Consolidation loss for continual learning.
        
        Returns:
            EWC regularization loss
        """
        if self.fisher_information is None or self.optimal_params is None:
            return torch.tensor(0.0, device=next(self.parameters()).device)
            
        loss = torch.tensor(0.0, device=next(self.parameters()).device)
        
        for name, param in self.named_parameters():
            if name in self.fisher_information:
                fisher = self.fisher_information[name]
                optimal = self.optimal_params[name]
                loss += (fisher * (param - optimal).pow(2)).sum()
                
        return self.ewc_lambda / 2 * loss
    
    def update_ewc_params(self, data_loader):
        """
        Update Fisher information and optimal parameters after training phase.
        
        Args:
            data_loader: DataLoader containing treasury data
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
        
        # Compute Fisher information
        self.eval()
        num_samples = 0
        
        for batch in data_loader:
            self.zero_grad()
            output = self.forward(batch)
            
            # Use output sum as pseudo-loss for Fisher computation
            loss = output.sum()
            loss.backward()
            
            for name, param in self.named_parameters():
                if param.grad is not None:
                    self.fisher_information[name] += param.grad.pow(2)
                    
            num_samples += 1
                    
        # Normalize
        if num_samples > 0:
            for name in self.fisher_information:
                self.fisher_information[name] /= num_samples


class ContinualRNNSRL(RNNBasedSRL):
    """
    Continual learning variant of RNN-based SRL.
    
    Uses Elastic Weight Consolidation to retain knowledge
    from previous training phases.
    """
    
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.is_continual = True
        
    def train_step(
        self,
        batch: torch.Tensor,
        optimizer: torch.optim.Optimizer,
        criterion: nn.Module
    ) -> Dict[str, float]:
        """
        Single training step with EWC regularization.
        
        Args:
            batch: Input batch
            optimizer: Optimizer
            criterion: Loss criterion
            
        Returns:
            Dictionary of losses
        """
        optimizer.zero_grad()
        
        output = self.forward(batch)
        
        # Main loss (to be defined by caller)
        main_loss = criterion(output)
        
        # EWC loss
        ewc_loss = self.compute_ewc_loss()
        
        total_loss = main_loss + ewc_loss
        total_loss.backward()
        
        optimizer.step()
        
        return {
            'main_loss': main_loss.item(),
            'ewc_loss': ewc_loss.item(),
            'total_loss': total_loss.item()
        }


class NonContinualRNNSRL(RNNBasedSRL):
    """
    Non-continual learning variant of RNN-based SRL.
    
    Does not use EWC - retrains from scratch each phase.
    Better for high-volatility markets with abrupt concept drift.
    """
    
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.is_continual = False
        
    def train_step(
        self,
        batch: torch.Tensor,
        optimizer: torch.optim.Optimizer,
        criterion: nn.Module
    ) -> Dict[str, float]:
        """
        Single training step without EWC.
        
        Args:
            batch: Input batch
            optimizer: Optimizer
            criterion: Loss criterion
            
        Returns:
            Dictionary of losses
        """
        optimizer.zero_grad()
        
        output = self.forward(batch)
        loss = criterion(output)
        
        loss.backward()
        optimizer.step()
        
        return {
            'loss': loss.item()
        }
    
    def compute_ewc_loss(self) -> torch.Tensor:
        """Non-continual variant returns zero EWC loss."""
        return torch.tensor(0.0, device=next(self.parameters()).device)

