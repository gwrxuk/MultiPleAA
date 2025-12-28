"""
TD3 (Twin Delayed Deep Deterministic Policy Gradient) Base Implementation

Used by both Intra-Asset and Inter-Asset RL algorithms.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Tuple, Dict, Optional, List
from collections import deque
import random
import logging

logger = logging.getLogger(__name__)


class ReplayBuffer:
    """
    Experience replay buffer for TD3.
    """
    
    def __init__(self, capacity: int = 100000):
        """
        Initialize replay buffer.
        
        Args:
            capacity: Maximum buffer size
        """
        self.buffer = deque(maxlen=capacity)
        
    def push(
        self,
        state: np.ndarray,
        action: np.ndarray,
        reward: float,
        next_state: np.ndarray,
        done: bool
    ):
        """
        Add transition to buffer.
        """
        self.buffer.append((state, action, reward, next_state, done))
        
    def sample(self, batch_size: int) -> Tuple[torch.Tensor, ...]:
        """
        Sample batch from buffer.
        
        Args:
            batch_size: Number of samples
            
        Returns:
            Tuple of (states, actions, rewards, next_states, dones)
        """
        batch = random.sample(self.buffer, min(batch_size, len(self.buffer)))
        
        states = torch.FloatTensor(np.array([t[0] for t in batch]))
        actions = torch.FloatTensor(np.array([t[1] for t in batch]))
        rewards = torch.FloatTensor(np.array([t[2] for t in batch])).unsqueeze(1)
        next_states = torch.FloatTensor(np.array([t[3] for t in batch]))
        dones = torch.FloatTensor(np.array([t[4] for t in batch])).unsqueeze(1)
        
        return states, actions, rewards, next_states, dones
    
    def __len__(self) -> int:
        return len(self.buffer)


class BaseActor(nn.Module):
    """
    Base actor network for TD3.
    """
    
    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        hidden_dims: List[int] = [256, 128],
        output_activation: str = 'softmax'
    ):
        """
        Initialize actor network.
        
        Args:
            state_dim: State dimension
            action_dim: Action dimension
            hidden_dims: Hidden layer dimensions
            output_activation: Output activation ('softmax', 'tanh', 'none')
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
            
        layers.append(nn.Linear(input_dim, action_dim))
        
        self.network = nn.Sequential(*layers)
        self.output_activation = output_activation
        
    def forward(self, state: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.
        
        Args:
            state: State tensor
            
        Returns:
            Action tensor
        """
        x = self.network(state)
        
        if self.output_activation == 'softmax':
            x = F.softmax(x, dim=-1)
        elif self.output_activation == 'tanh':
            x = torch.tanh(x)
            
        return x


class BaseCritic(nn.Module):
    """
    Base critic network for TD3 (Q-network).
    """
    
    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        hidden_dims: List[int] = [256, 128]
    ):
        """
        Initialize critic network.
        
        Args:
            state_dim: State dimension
            action_dim: Action dimension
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
            action: Action tensor
            
        Returns:
            Q-value
        """
        x = torch.cat([state, action], dim=-1)
        return self.network(x)


class TD3Agent:
    """
    TD3 Agent with:
    - Clipped double Q-learning
    - Target policy smoothing
    - Delayed policy updates
    - Dynamic delay (from paper)
    """
    
    def __init__(
        self,
        state_dim: int,
        action_dim: int,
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
        device: str = 'cuda'
    ):
        """
        Initialize TD3 agent.
        
        Args:
            state_dim: State dimension
            action_dim: Action dimension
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
            device: Device (cuda/cpu)
        """
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')
        self.action_dim = action_dim
        self.gamma = gamma
        self.tau = tau
        self.exploration_noise = exploration_noise
        self.policy_noise = policy_noise
        self.noise_clip = noise_clip
        self.delay_alpha = delay_alpha
        self.delay_beta = delay_beta
        
        # Actor networks
        self.actor = BaseActor(state_dim, action_dim, hidden_dims).to(self.device)
        self.actor_target = BaseActor(state_dim, action_dim, hidden_dims).to(self.device)
        self.actor_target.load_state_dict(self.actor.state_dict())
        
        # Critic networks (twin Q-networks)
        self.critic1 = BaseCritic(state_dim, action_dim, hidden_dims).to(self.device)
        self.critic2 = BaseCritic(state_dim, action_dim, hidden_dims).to(self.device)
        self.critic1_target = BaseCritic(state_dim, action_dim, hidden_dims).to(self.device)
        self.critic2_target = BaseCritic(state_dim, action_dim, hidden_dims).to(self.device)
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
        
        # Training step counter
        self.total_steps = 0
        self.current_epoch = 0
        
    def compute_delay(self, epoch: int) -> int:
        """
        Compute dynamic delay value.
        
        Args:
            epoch: Current epoch
            
        Returns:
            Delay value
        """
        return (epoch % self.delay_alpha) + self.delay_beta
    
    def select_action(
        self,
        state: np.ndarray,
        explore: bool = True
    ) -> np.ndarray:
        """
        Select action using actor network.
        
        Args:
            state: Current state
            explore: Whether to add exploration noise
            
        Returns:
            Action array
        """
        state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)
        
        with torch.no_grad():
            action = self.actor(state_tensor).cpu().numpy()[0]
            
        if explore:
            noise = np.random.normal(0, self.exploration_noise, size=action.shape)
            action = action + noise
            action = np.clip(action, 0, 1)  # For softmax output
            action = action / action.sum()  # Normalize
            
        return action
    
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
        states, actions, rewards, next_states, dones = self.replay_buffer.sample(batch_size)
        states = states.to(self.device)
        actions = actions.to(self.device)
        rewards = rewards.to(self.device)
        next_states = next_states.to(self.device)
        dones = dones.to(self.device)
        
        # Target policy smoothing
        with torch.no_grad():
            noise = (torch.randn_like(actions) * self.policy_noise).clamp(
                -self.noise_clip, self.noise_clip
            )
            next_actions = self.actor_target(next_states) + noise
            next_actions = next_actions.clamp(0, 1)
            next_actions = next_actions / next_actions.sum(dim=-1, keepdim=True)
            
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
            # Update actor
            actor_loss = -self.critic1(states, self.actor(states)).mean()
            
            self.actor_optimizer.zero_grad()
            actor_loss.backward()
            self.actor_optimizer.step()
            
            losses['actor_loss'] = actor_loss.item()
            
            # Soft update target networks
            self._soft_update()
            
        self.total_steps += 1
        
        return losses
    
    def _soft_update(self):
        """Soft update target networks."""
        for target_param, param in zip(
            self.actor_target.parameters(), self.actor.parameters()
        ):
            target_param.data.copy_(
                self.tau * param.data + (1 - self.tau) * target_param.data
            )
            
        for target_param, param in zip(
            self.critic1_target.parameters(), self.critic1.parameters()
        ):
            target_param.data.copy_(
                self.tau * param.data + (1 - self.tau) * target_param.data
            )
            
        for target_param, param in zip(
            self.critic2_target.parameters(), self.critic2.parameters()
        ):
            target_param.data.copy_(
                self.tau * param.data + (1 - self.tau) * target_param.data
            )
            
    def save(self, path: str):
        """Save model checkpoint."""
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
        """Load model checkpoint."""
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

