"""
Inter-Asset RL Module

Determines investment ratios among asset classes (stocks, bonds, commodities, cash).
Uses TD3 algorithm with both non-continual and continual learning agents.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Dict, List, Tuple, Optional
import logging

from .td3 import ReplayBuffer
from .gnn_srl import GNNBasedSRL
from .rnn_srl import RNNBasedSRL

logger = logging.getLogger(__name__)


class InterAssetActor(nn.Module):
    """
    Actor network for inter-asset RL.
    
    Takes concatenated states from GNN-SRL (for stocks, bonds, commodities)
    and RNN-SRL (for treasuries/interest rates) to output asset allocation.
    """
    
    def __init__(
        self,
        gnn_state_dim: int,  # Per asset class
        rnn_state_dim: int,
        num_asset_classes: int = 4,  # stocks, bonds, commodities, cash
        hidden_dims: List[int] = [256, 128]
    ):
        """
        Initialize actor.
        
        Args:
            gnn_state_dim: GNN state dimension per asset class
            rnn_state_dim: RNN state dimension for treasuries
            num_asset_classes: Number of asset classes
            hidden_dims: Hidden layer dimensions
        """
        super().__init__()
        
        # 3 GNN states (stocks, bonds, commodities) + 1 RNN state (treasuries)
        state_dim = 3 * gnn_state_dim + rnn_state_dim
        
        layers = []
        input_dim = state_dim
        
        for hidden_dim in hidden_dims:
            layers.extend([
                nn.Linear(input_dim, hidden_dim),
                nn.LeakyReLU()
            ])
            input_dim = hidden_dim
            
        layers.append(nn.Linear(input_dim, num_asset_classes))
        
        self.network = nn.Sequential(*layers)
        self.num_asset_classes = num_asset_classes
        
    def forward(self, state: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.
        
        Args:
            state: Concatenated state from GNN-SRL and RNN-SRL
            
        Returns:
            Asset allocation (softmax probabilities)
        """
        logits = self.network(state)
        return F.softmax(logits, dim=-1)


class InterAssetCritic(nn.Module):
    """
    Critic network for inter-asset RL.
    
    Includes its own RNN-based SRL for processing treasury data.
    """
    
    def __init__(
        self,
        gnn_state_dim: int,
        rnn_state_dim: int,
        num_asset_classes: int = 4,
        hidden_dims: List[int] = [256, 128]
    ):
        """
        Initialize critic.
        
        Args:
            gnn_state_dim: GNN state dimension per asset class
            rnn_state_dim: RNN state dimension
            num_asset_classes: Number of asset classes
            hidden_dims: Hidden layer dimensions
        """
        super().__init__()
        
        # State dimension + action dimension
        state_dim = 3 * gnn_state_dim + rnn_state_dim
        input_dim = state_dim + num_asset_classes
        
        layers = []
        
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
            state: Concatenated state
            action: Asset allocation action
            
        Returns:
            Q-value
        """
        x = torch.cat([state, action], dim=-1)
        return self.network(x)


class InterAssetRL:
    """
    Inter-Asset RL Agent for asset allocation.
    
    Implements Algorithm 3 from the paper:
    - Combines GNN-based SRL states from all asset classes
    - Uses RNN-based SRL to capture interest rate changes
    - TD3 for learning
    - Supports both non-continual and continual learning
    - Behavior cloning for expert guidance
    """
    
    def __init__(
        self,
        gnn_srls: Dict[str, GNNBasedSRL],  # For stocks, bonds, commodities
        rnn_srl_nc: RNNBasedSRL,  # Non-continual RNN-SRL
        rnn_srl_c: RNNBasedSRL,   # Continual RNN-SRL
        gnn_state_dim: int,
        rnn_state_dim: int,
        num_asset_classes: int = 4,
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
        ewc_lambda: float = 1000,
        device: str = 'cuda'
    ):
        """
        Initialize Inter-Asset RL agent.
        
        Args:
            gnn_srls: Dictionary of pretrained GNN-SRLs
            rnn_srl_nc: Non-continual RNN-SRL for actor
            rnn_srl_c: Continual RNN-SRL for actor
            gnn_state_dim: GNN state dimension
            rnn_state_dim: RNN state dimension
            num_asset_classes: Number of asset classes
            hidden_dims: Hidden layer dimensions
            actor_lr: Actor learning rate
            critic_lr: Critic learning rate
            gamma: Discount factor
            tau: Soft update coefficient
            exploration_noise: Exploration noise
            policy_noise: Policy noise
            noise_clip: Noise clip
            delay_alpha: Dynamic delay α
            delay_beta: Dynamic delay β
            bc_weight: Behavior cloning weight
            ewc_lambda: EWC regularization weight
            device: Device
        """
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')
        self.num_asset_classes = num_asset_classes
        self.gamma = gamma
        self.tau = tau
        self.exploration_noise = exploration_noise
        self.policy_noise = policy_noise
        self.noise_clip = noise_clip
        self.delay_alpha = delay_alpha
        self.delay_beta = delay_beta
        self.bc_weight = bc_weight
        self.ewc_lambda = ewc_lambda
        
        # GNN-based SRLs (pretrained, frozen)
        self.gnn_srls = {k: v.to(self.device) for k, v in gnn_srls.items()}
        for gnn in self.gnn_srls.values():
            gnn.eval()
            for param in gnn.parameters():
                param.requires_grad = False
                
        # RNN-based SRLs for actors (trainable)
        self.rnn_srl_nc_actor = rnn_srl_nc.to(self.device)
        self.rnn_srl_c_actor = rnn_srl_c.to(self.device)
        
        # RNN-based SRLs for critics (separate, trainable)
        self.rnn_srl_nc_critic1 = RNNBasedSRL(
            output_dim=rnn_state_dim
        ).to(self.device)
        self.rnn_srl_nc_critic2 = RNNBasedSRL(
            output_dim=rnn_state_dim
        ).to(self.device)
        self.rnn_srl_c_critic1 = RNNBasedSRL(
            output_dim=rnn_state_dim,
            ewc_lambda=ewc_lambda
        ).to(self.device)
        self.rnn_srl_c_critic2 = RNNBasedSRL(
            output_dim=rnn_state_dim,
            ewc_lambda=ewc_lambda
        ).to(self.device)
        
        # Non-continual agent
        self.nc_actor = InterAssetActor(
            gnn_state_dim, rnn_state_dim, num_asset_classes, hidden_dims
        ).to(self.device)
        self.nc_actor_target = InterAssetActor(
            gnn_state_dim, rnn_state_dim, num_asset_classes, hidden_dims
        ).to(self.device)
        self.nc_actor_target.load_state_dict(self.nc_actor.state_dict())
        
        self.nc_critic1 = InterAssetCritic(
            gnn_state_dim, rnn_state_dim, num_asset_classes, hidden_dims
        ).to(self.device)
        self.nc_critic2 = InterAssetCritic(
            gnn_state_dim, rnn_state_dim, num_asset_classes, hidden_dims
        ).to(self.device)
        self.nc_critic1_target = InterAssetCritic(
            gnn_state_dim, rnn_state_dim, num_asset_classes, hidden_dims
        ).to(self.device)
        self.nc_critic2_target = InterAssetCritic(
            gnn_state_dim, rnn_state_dim, num_asset_classes, hidden_dims
        ).to(self.device)
        self.nc_critic1_target.load_state_dict(self.nc_critic1.state_dict())
        self.nc_critic2_target.load_state_dict(self.nc_critic2.state_dict())
        
        # Continual agent (same structure, but uses EWC)
        self.c_actor = InterAssetActor(
            gnn_state_dim, rnn_state_dim, num_asset_classes, hidden_dims
        ).to(self.device)
        self.c_actor_target = InterAssetActor(
            gnn_state_dim, rnn_state_dim, num_asset_classes, hidden_dims
        ).to(self.device)
        self.c_actor_target.load_state_dict(self.c_actor.state_dict())
        
        self.c_critic1 = InterAssetCritic(
            gnn_state_dim, rnn_state_dim, num_asset_classes, hidden_dims
        ).to(self.device)
        self.c_critic2 = InterAssetCritic(
            gnn_state_dim, rnn_state_dim, num_asset_classes, hidden_dims
        ).to(self.device)
        self.c_critic1_target = InterAssetCritic(
            gnn_state_dim, rnn_state_dim, num_asset_classes, hidden_dims
        ).to(self.device)
        self.c_critic2_target = InterAssetCritic(
            gnn_state_dim, rnn_state_dim, num_asset_classes, hidden_dims
        ).to(self.device)
        self.c_critic1_target.load_state_dict(self.c_critic1.state_dict())
        self.c_critic2_target.load_state_dict(self.c_critic2.state_dict())
        
        # EWC parameters for continual agent
        self.fisher_information: Dict[str, torch.Tensor] = {}
        self.optimal_params: Dict[str, torch.Tensor] = {}
        
        # Optimizers
        nc_actor_params = list(self.nc_actor.parameters()) + list(self.rnn_srl_nc_actor.parameters())
        nc_critic_params = (
            list(self.nc_critic1.parameters()) + 
            list(self.nc_critic2.parameters()) +
            list(self.rnn_srl_nc_critic1.parameters()) +
            list(self.rnn_srl_nc_critic2.parameters())
        )
        
        c_actor_params = list(self.c_actor.parameters()) + list(self.rnn_srl_c_actor.parameters())
        c_critic_params = (
            list(self.c_critic1.parameters()) + 
            list(self.c_critic2.parameters()) +
            list(self.rnn_srl_c_critic1.parameters()) +
            list(self.rnn_srl_c_critic2.parameters())
        )
        
        self.nc_actor_optimizer = torch.optim.Adam(nc_actor_params, lr=actor_lr)
        self.nc_critic_optimizer = torch.optim.Adam(nc_critic_params, lr=critic_lr)
        self.c_actor_optimizer = torch.optim.Adam(c_actor_params, lr=actor_lr)
        self.c_critic_optimizer = torch.optim.Adam(c_critic_params, lr=critic_lr)
        
        # Replay buffer
        self.replay_buffer = ReplayBuffer()
        
        # Counters
        self.total_steps = 0
        self.current_epoch = 0
        
    def compute_delay(self, epoch: int) -> int:
        """Compute dynamic delay value."""
        return (epoch % self.delay_alpha) + self.delay_beta
    
    def get_gnn_states(
        self,
        asset_features: Dict[str, torch.Tensor]
    ) -> torch.Tensor:
        """
        Get concatenated states from GNN-SRLs.
        
        Args:
            asset_features: Dictionary of features for each asset class
            
        Returns:
            Concatenated GNN states
        """
        states = []
        
        for asset_class in ['stocks', 'bonds', 'commodities']:
            if asset_class in asset_features:
                features = asset_features[asset_class].to(self.device)
                with torch.no_grad():
                    output = self.gnn_srls[asset_class](features)
                    states.append(output['avg_rankings'])
                    
        return torch.cat(states, dim=-1)
    
    def select_action(
        self,
        gnn_states: torch.Tensor,
        treasury_features: torch.Tensor,
        explore: bool = True
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Select actions from both agents.
        
        Args:
            gnn_states: Concatenated GNN states
            treasury_features: Treasury data for RNN-SRL
            explore: Whether to add exploration noise
            
        Returns:
            Tuple of (nc_action, c_action)
        """
        treasury_features = treasury_features.to(self.device)
        
        # Non-continual agent
        nc_rnn_state = self.rnn_srl_nc_actor(treasury_features)
        nc_state = torch.cat([gnn_states, nc_rnn_state], dim=-1)
        nc_action = self.nc_actor(nc_state.unsqueeze(0)).squeeze(0)
        
        # Continual agent
        c_rnn_state = self.rnn_srl_c_actor(treasury_features)
        c_state = torch.cat([gnn_states, c_rnn_state], dim=-1)
        c_action = self.c_actor(c_state.unsqueeze(0)).squeeze(0)
        
        nc_action = nc_action.detach().cpu().numpy()
        c_action = c_action.detach().cpu().numpy()
        
        if explore:
            noise_nc = np.random.normal(0, self.exploration_noise, size=nc_action.shape)
            noise_c = np.random.normal(0, self.exploration_noise, size=c_action.shape)
            
            nc_action = np.clip(nc_action + noise_nc, 0, 1)
            c_action = np.clip(c_action + noise_c, 0, 1)
            
            nc_action = nc_action / nc_action.sum()
            c_action = c_action / c_action.sum()
            
        return nc_action, c_action
    
    def aggregate_actions(
        self,
        nc_action: np.ndarray,
        c_action: np.ndarray
    ) -> np.ndarray:
        """
        Aggregate non-continual and continual actions.
        
        Args:
            nc_action: Non-continual action
            c_action: Continual action
            
        Returns:
            Aggregated action
        """
        return (nc_action + c_action) / 2
    
    def compute_reward(
        self,
        portfolio_value: float,
        initial_value: float,
        max_drawdown: float,
        day: int,
        trading_days_per_year: int = 252
    ) -> float:
        """
        Compute inter-asset reward (Calmar ratio).
        
        Args:
            portfolio_value: Current portfolio value
            initial_value: Initial portfolio value
            max_drawdown: Maximum drawdown
            day: Current day
            trading_days_per_year: Trading days per year
            
        Returns:
            Calmar ratio
        """
        # CAGR
        years = day / trading_days_per_year
        if years > 0:
            cagr = (portfolio_value / initial_value) ** (1 / years) - 1
        else:
            cagr = 0
            
        # Calmar ratio
        if max_drawdown > 0:
            calmar = cagr / max_drawdown
        else:
            calmar = cagr
            
        return calmar
    
    def compute_ewc_loss(self) -> torch.Tensor:
        """Compute EWC loss for continual agent."""
        if not self.fisher_information:
            return torch.tensor(0.0, device=self.device)
            
        loss = torch.tensor(0.0, device=self.device)
        
        # Actor
        for name, param in self.c_actor.named_parameters():
            key = f'c_actor.{name}'
            if key in self.fisher_information:
                fisher = self.fisher_information[key]
                optimal = self.optimal_params[key]
                loss += (fisher * (param - optimal).pow(2)).sum()
                
        # Critics
        for name, param in self.c_critic1.named_parameters():
            key = f'c_critic1.{name}'
            if key in self.fisher_information:
                fisher = self.fisher_information[key]
                optimal = self.optimal_params[key]
                loss += (fisher * (param - optimal).pow(2)).sum()
                
        return self.ewc_lambda / 2 * loss
    
    def train_step(self, batch_size: int = 64) -> Dict[str, float]:
        """
        Single training step for both agents.
        
        Args:
            batch_size: Batch size
            
        Returns:
            Dictionary of losses
        """
        if len(self.replay_buffer) < batch_size:
            return {}
            
        batch = self.replay_buffer.sample(batch_size)
        states, actions, rewards, next_states, dones = batch
        
        states = states.to(self.device)
        actions = actions.to(self.device)
        rewards = rewards.to(self.device)
        next_states = next_states.to(self.device)
        dones = dones.to(self.device)
        
        losses = {}
        
        # Train non-continual agent
        nc_losses = self._train_agent_step(
            states, actions, rewards, next_states, dones,
            self.nc_actor, self.nc_actor_target,
            self.nc_critic1, self.nc_critic2,
            self.nc_critic1_target, self.nc_critic2_target,
            self.nc_actor_optimizer, self.nc_critic_optimizer,
            use_ewc=False
        )
        losses.update({f'nc_{k}': v for k, v in nc_losses.items()})
        
        # Train continual agent
        c_losses = self._train_agent_step(
            states, actions, rewards, next_states, dones,
            self.c_actor, self.c_actor_target,
            self.c_critic1, self.c_critic2,
            self.c_critic1_target, self.c_critic2_target,
            self.c_actor_optimizer, self.c_critic_optimizer,
            use_ewc=True
        )
        losses.update({f'c_{k}': v for k, v in c_losses.items()})
        
        self.total_steps += 1
        
        return losses
    
    def _train_agent_step(
        self,
        states, actions, rewards, next_states, dones,
        actor, actor_target,
        critic1, critic2,
        critic1_target, critic2_target,
        actor_optimizer, critic_optimizer,
        use_ewc: bool
    ) -> Dict[str, float]:
        """Train single agent."""
        
        # Target policy smoothing
        with torch.no_grad():
            noise = (torch.randn_like(actions) * self.policy_noise).clamp(
                -self.noise_clip, self.noise_clip
            )
            next_actions = actor_target(next_states) + noise
            next_actions = torch.clamp(next_actions, 0, 1)
            next_actions = next_actions / (next_actions.sum(dim=-1, keepdim=True) + 1e-8)
            
            target_q1 = critic1_target(next_states, next_actions)
            target_q2 = critic2_target(next_states, next_actions)
            target_q = torch.min(target_q1, target_q2)
            target_value = rewards + (1 - dones) * self.gamma * target_q
            
        # Update critics
        current_q1 = critic1(states, actions)
        current_q2 = critic2(states, actions)
        
        critic_loss = F.mse_loss(current_q1, target_value) + F.mse_loss(current_q2, target_value)
        
        if use_ewc:
            critic_loss = critic_loss + self.compute_ewc_loss()
            
        critic_optimizer.zero_grad()
        critic_loss.backward()
        critic_optimizer.step()
        
        losses = {'critic_loss': critic_loss.item()}
        
        # Delayed policy update
        delay = self.compute_delay(self.current_epoch)
        if self.total_steps % delay == 0:
            actor_actions = actor(states)
            actor_loss = -critic1(states, actor_actions).mean()
            
            if use_ewc:
                actor_loss = actor_loss + self.compute_ewc_loss()
                
            actor_optimizer.zero_grad()
            actor_loss.backward()
            actor_optimizer.step()
            
            losses['actor_loss'] = actor_loss.item()
            
            # Soft update
            self._soft_update_pair(actor, actor_target)
            self._soft_update_pair(critic1, critic1_target)
            self._soft_update_pair(critic2, critic2_target)
            
        return losses
    
    def _soft_update_pair(self, source, target):
        """Soft update target from source."""
        for target_param, param in zip(target.parameters(), source.parameters()):
            target_param.data.copy_(
                self.tau * param.data + (1 - self.tau) * target_param.data
            )
            
    def save(self, path: str):
        """Save checkpoint."""
        torch.save({
            'nc_actor': self.nc_actor.state_dict(),
            'nc_critic1': self.nc_critic1.state_dict(),
            'nc_critic2': self.nc_critic2.state_dict(),
            'c_actor': self.c_actor.state_dict(),
            'c_critic1': self.c_critic1.state_dict(),
            'c_critic2': self.c_critic2.state_dict(),
            'rnn_srl_nc_actor': self.rnn_srl_nc_actor.state_dict(),
            'rnn_srl_c_actor': self.rnn_srl_c_actor.state_dict(),
            'total_steps': self.total_steps,
            'current_epoch': self.current_epoch
        }, path)
        
    def load(self, path: str):
        """Load checkpoint."""
        checkpoint = torch.load(path, map_location=self.device)
        self.nc_actor.load_state_dict(checkpoint['nc_actor'])
        self.nc_critic1.load_state_dict(checkpoint['nc_critic1'])
        self.nc_critic2.load_state_dict(checkpoint['nc_critic2'])
        self.c_actor.load_state_dict(checkpoint['c_actor'])
        self.c_critic1.load_state_dict(checkpoint['c_critic1'])
        self.c_critic2.load_state_dict(checkpoint['c_critic2'])
        self.rnn_srl_nc_actor.load_state_dict(checkpoint['rnn_srl_nc_actor'])
        self.rnn_srl_c_actor.load_state_dict(checkpoint['rnn_srl_c_actor'])
        self.total_steps = checkpoint['total_steps']
        self.current_epoch = checkpoint['current_epoch']

