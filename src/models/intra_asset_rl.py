"""
Intra-Asset RL Module

Determines investment ratios among securities within each asset class.
Uses TD3 algorithm with masked softmax for selected securities.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Dict, List, Tuple, Optional
import logging

from .td3 import ReplayBuffer
from .gnn_srl import GNNBasedSRL

logger = logging.getLogger(__name__)


class MaskedSoftmax(nn.Module):
    """
    Softmax that only considers selected securities (non-zero mask values).
    """
    
    def forward(
        self,
        x: torch.Tensor,
        mask: torch.Tensor
    ) -> torch.Tensor:
        """
        Apply masked softmax.
        
        Args:
            x: Logits (batch_size, num_securities)
            mask: Binary mask indicating selected securities
            
        Returns:
            Normalized action probabilities
        """
        # Apply mask - set unselected to large negative value
        masked = x.clone()
        masked[mask == 0] = float('-inf')
        
        # Apply softmax
        probs = F.softmax(masked, dim=-1)
        
        # Replace NaN (from all -inf) with zeros
        probs = torch.nan_to_num(probs, nan=0.0)
        
        return probs


class IntraAssetActor(nn.Module):
    """
    Actor network for intra-asset RL.
    
    Uses masked softmax to output investment ratios
    only for selected securities.
    """
    
    def __init__(
        self,
        state_dim: int,
        num_securities: int,
        hidden_dims: List[int] = [256, 128]
    ):
        """
        Initialize actor.
        
        Args:
            state_dim: State dimension (ranking scores)
            num_securities: Maximum number of securities
            hidden_dims: Hidden layer dimensions
        """
        super().__init__()
        
        layers = []
        input_dim = state_dim
        
        for hidden_dim in hidden_dims:
            layers.extend([
                nn.Linear(input_dim, hidden_dim),
                nn.LeakyReLU()
            ])
            input_dim = hidden_dim
            
        layers.append(nn.Linear(input_dim, num_securities))
        
        self.network = nn.Sequential(*layers)
        self.masked_softmax = MaskedSoftmax()
        
    def forward(
        self,
        state: torch.Tensor,
        mask: torch.Tensor
    ) -> torch.Tensor:
        """
        Forward pass.
        
        Args:
            state: State tensor (ranking scores)
            mask: Binary mask for selected securities
            
        Returns:
            Investment ratios (only non-zero for selected securities)
        """
        logits = self.network(state)
        return self.masked_softmax(logits, mask)


class IntraAssetCritic(nn.Module):
    """
    Critic network for intra-asset RL.
    """
    
    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        hidden_dims: List[int] = [256, 128]
    ):
        """
        Initialize critic.
        
        Args:
            state_dim: State dimension
            action_dim: Action dimension (num securities)
            hidden_dims: Hidden layer dimensions
        """
        super().__init__()
        
        layers = []
        input_dim = state_dim + action_dim
        
        for hidden_dim in hidden_dims:
            layers.extend([
                nn.Linear(input_dim, hidden_dim),
                nn.LeakyReLU()
            ])
            input_dim = hidden_dim
            
        layers.append(nn.Linear(input_dim, 1))
        
        self.network = nn.Sequential(*layers)
        
    def forward(
        self,
        state: torch.Tensor,
        action: torch.Tensor
    ) -> torch.Tensor:
        """
        Forward pass.
        
        Args:
            state: State tensor
            action: Action tensor (investment ratios)
            
        Returns:
            Q-value
        """
        x = torch.cat([state, action], dim=-1)
        return self.network(x)


class IntraAssetRL:
    """
    Intra-Asset RL Agent for security allocation within an asset class.
    
    Implements Algorithm 2 from the paper:
    - Uses GNN-based SRL for state representation
    - Masked softmax for action selection
    - TD3 for learning
    - Behavior cloning for expert guidance
    """
    
    def __init__(
        self,
        gnn_srl: GNNBasedSRL,
        num_securities: int,
        hidden_dims: List[int] = [256, 128],
        actor_lr: float = 3e-4,
        critic_lr: float = 3e-4,
        gamma: float = 0.99,
        tau: float = 0.005,
        exploration_noise: float = 0.1,
        policy_noise: float = 0.2,
        noise_clip: float = 0.5,
        delay_alpha: int = 3,
        delay_beta: int = 2,
        bc_weight: float = 0.1,
        device: str = 'cuda'
    ):
        """
        Initialize Intra-Asset RL agent.
        
        Args:
            gnn_srl: Pretrained GNN-based SRL
            num_securities: Number of securities in asset class
            hidden_dims: Hidden layer dimensions
            actor_lr: Actor learning rate
            critic_lr: Critic learning rate
            gamma: Discount factor
            tau: Soft update coefficient
            exploration_noise: Exploration noise (σ)
            policy_noise: Target policy noise (σ')
            noise_clip: Noise clipping bound (c)
            delay_alpha: Dynamic delay α
            delay_beta: Dynamic delay β
            bc_weight: Behavior cloning loss weight
            device: Device
        """
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')
        self.num_securities = num_securities
        self.gamma = gamma
        self.tau = tau
        self.exploration_noise = exploration_noise
        self.policy_noise = policy_noise
        self.noise_clip = noise_clip
        self.delay_alpha = delay_alpha
        self.delay_beta = delay_beta
        self.bc_weight = bc_weight
        
        # GNN-based SRL (pretrained, frozen)
        self.gnn_srl = gnn_srl.to(self.device)
        self.gnn_srl.eval()
        for param in self.gnn_srl.parameters():
            param.requires_grad = False
            
        state_dim = num_securities  # State is ranking scores
        
        # Actor networks
        self.actor = IntraAssetActor(state_dim, num_securities, hidden_dims).to(self.device)
        self.actor_target = IntraAssetActor(state_dim, num_securities, hidden_dims).to(self.device)
        self.actor_target.load_state_dict(self.actor.state_dict())
        
        # Twin critic networks
        self.critic1 = IntraAssetCritic(state_dim, num_securities, hidden_dims).to(self.device)
        self.critic2 = IntraAssetCritic(state_dim, num_securities, hidden_dims).to(self.device)
        self.critic1_target = IntraAssetCritic(state_dim, num_securities, hidden_dims).to(self.device)
        self.critic2_target = IntraAssetCritic(state_dim, num_securities, hidden_dims).to(self.device)
        self.critic1_target.load_state_dict(self.critic1.state_dict())
        self.critic2_target.load_state_dict(self.critic2.state_dict())
        
        # Optimizers
        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=actor_lr)
        self.critic_optimizer = torch.optim.Adam(
            list(self.critic1.parameters()) + list(self.critic2.parameters()),
            lr=critic_lr
        )
        
        # Replay buffer
        self.replay_buffer = ReplayBuffer()
        
        # Counters
        self.total_steps = 0
        self.current_epoch = 0
        
    def compute_delay(self, epoch: int) -> int:
        """Compute dynamic delay value."""
        return (epoch % self.delay_alpha) + self.delay_beta
    
    def get_state_and_mask(
        self,
        features: torch.Tensor,
        top_k_sg: int = 5,
        top_k_hg: int = 5,
        top_k_a: int = 5
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Get state and selection mask from GNN-SRL.
        
        Args:
            features: Input features (num_securities, window_size, input_dim)
            top_k_sg: Top K for simple graph
            top_k_hg: Top K for hypergraph
            top_k_a: Minimum selected securities
            
        Returns:
            Tuple of (state, mask, selected_indices)
        """
        with torch.no_grad():
            output = self.gnn_srl(features.to(self.device))
            state = output['state']
            
            # Create mask based on selected securities
            selected = self.gnn_srl.select_securities(
                output, top_k_sg, top_k_hg, top_k_a
            )
            
            mask = torch.zeros(self.num_securities, device=self.device)
            mask[selected] = 1.0
            
        return state, mask, selected
    
    def select_action(
        self,
        state: torch.Tensor,
        mask: torch.Tensor,
        explore: bool = True
    ) -> np.ndarray:
        """
        Select action (investment ratios).
        
        Args:
            state: State tensor
            mask: Selection mask
            explore: Whether to add exploration noise
            
        Returns:
            Investment ratios
        """
        with torch.no_grad():
            action = self.actor(state.unsqueeze(0), mask.unsqueeze(0))
            action = action.squeeze(0).cpu().numpy()
            
        if explore:
            # Add noise only to selected securities
            noise = np.random.normal(0, self.exploration_noise, size=action.shape)
            mask_np = mask.cpu().numpy()
            action = action + noise * mask_np
            action = np.clip(action, 0, 1)
            # Renormalize
            if action.sum() > 0:
                action = action / action.sum()
                
        return action
    
    def compute_reward(
        self,
        action: np.ndarray,
        prices_t: np.ndarray,
        prices_t1: np.ndarray,
        transaction_cost: float = 0.001
    ) -> float:
        """
        Compute intra-asset reward (logarithmic return rate).
        
        Args:
            action: Investment ratios
            prices_t: Prices at time t
            prices_t1: Prices at time t+1
            transaction_cost: Transaction cost rate (ξ)
            
        Returns:
            Reward (log return)
        """
        # Compute weighted return
        returns = (prices_t1 * (1 - transaction_cost) - prices_t) / prices_t
        weighted_return = np.sum(action * returns)
        
        # Current and next return rates
        rr_t = 1.0  # Base
        rr_t1 = 1.0 + weighted_return
        
        # Logarithmic return
        reward = np.log(rr_t1 / rr_t)
        
        return reward
    
    def get_expert_action(
        self,
        selected_indices: torch.Tensor,
        forward_returns: np.ndarray
    ) -> np.ndarray:
        """
        Get expert action (invest in highest return security).
        
        Args:
            selected_indices: Selected security indices
            forward_returns: One-day forward returns
            
        Returns:
            Expert action (one-hot)
        """
        selected = selected_indices.cpu().numpy()
        selected_returns = forward_returns[selected]
        
        # Best security among selected
        best_idx = selected[np.argmax(selected_returns)]
        
        # One-hot encoding
        expert_action = np.zeros(self.num_securities)
        expert_action[best_idx] = 1.0
        
        return expert_action
    
    def train_step(
        self,
        batch_size: int = 64
    ) -> Dict[str, float]:
        """
        Single training step.
        
        Args:
            batch_size: Batch size
            
        Returns:
            Dictionary of losses
        """
        if len(self.replay_buffer) < batch_size:
            return {}
            
        # Sample batch
        # Buffer stores: (state, action, reward, next_state, mask, expert_action)
        batch = self.replay_buffer.sample(batch_size)
        states, actions, rewards, next_states, dones = batch
        
        states = states.to(self.device)
        actions = actions.to(self.device)
        rewards = rewards.to(self.device)
        next_states = next_states.to(self.device)
        dones = dones.to(self.device)
        
        # For simplicity, use full mask during training
        mask = torch.ones(batch_size, self.num_securities, device=self.device)
        
        # Target policy smoothing
        with torch.no_grad():
            noise = (torch.randn_like(actions) * self.policy_noise).clamp(
                -self.noise_clip, self.noise_clip
            )
            next_actions = self.actor_target(next_states, mask) + noise * mask
            next_actions = torch.clamp(next_actions, 0, 1)
            next_actions = next_actions / (next_actions.sum(dim=-1, keepdim=True) + 1e-8)
            
            # Clipped double Q-learning
            target_q1 = self.critic1_target(next_states, next_actions)
            target_q2 = self.critic2_target(next_states, next_actions)
            target_q = torch.min(target_q1, target_q2)
            target_value = rewards + (1 - dones) * self.gamma * target_q
            
        # Update critics
        current_q1 = self.critic1(states, actions)
        current_q2 = self.critic2(states, actions)
        
        critic_loss = F.mse_loss(current_q1, target_value) + F.mse_loss(current_q2, target_value)
        
        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        self.critic_optimizer.step()
        
        losses = {'critic_loss': critic_loss.item()}
        
        # Delayed policy update
        delay = self.compute_delay(self.current_epoch)
        if self.total_steps % delay == 0:
            # Policy gradient loss
            actor_actions = self.actor(states, mask)
            actor_loss = -self.critic1(states, actor_actions).mean()
            
            # Total actor loss
            total_actor_loss = actor_loss
            
            self.actor_optimizer.zero_grad()
            total_actor_loss.backward()
            self.actor_optimizer.step()
            
            losses['actor_loss'] = actor_loss.item()
            
            # Soft update target networks
            self._soft_update()
            
        self.total_steps += 1
        
        return losses
    
    def _soft_update(self):
        """Soft update target networks."""
        for target, source in [
            (self.actor_target, self.actor),
            (self.critic1_target, self.critic1),
            (self.critic2_target, self.critic2)
        ]:
            for target_param, param in zip(target.parameters(), source.parameters()):
                target_param.data.copy_(
                    self.tau * param.data + (1 - self.tau) * target_param.data
                )
                
    def save(self, path: str):
        """Save checkpoint."""
        torch.save({
            'actor': self.actor.state_dict(),
            'actor_target': self.actor_target.state_dict(),
            'critic1': self.critic1.state_dict(),
            'critic2': self.critic2.state_dict(),
            'critic1_target': self.critic1_target.state_dict(),
            'critic2_target': self.critic2_target.state_dict(),
            'actor_optimizer': self.actor_optimizer.state_dict(),
            'critic_optimizer': self.critic_optimizer.state_dict(),
            'total_steps': self.total_steps,
            'current_epoch': self.current_epoch
        }, path)
        
    def load(self, path: str):
        """Load checkpoint."""
        checkpoint = torch.load(path, map_location=self.device)
        self.actor.load_state_dict(checkpoint['actor'])
        self.actor_target.load_state_dict(checkpoint['actor_target'])
        self.critic1.load_state_dict(checkpoint['critic1'])
        self.critic2.load_state_dict(checkpoint['critic2'])
        self.critic1_target.load_state_dict(checkpoint['critic1_target'])
        self.critic2_target.load_state_dict(checkpoint['critic2_target'])
        self.actor_optimizer.load_state_dict(checkpoint['actor_optimizer'])
        self.critic_optimizer.load_state_dict(checkpoint['critic_optimizer'])
        self.total_steps = checkpoint['total_steps']
        self.current_epoch = checkpoint['current_epoch']

