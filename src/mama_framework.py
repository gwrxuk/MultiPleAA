"""
MAMA Framework - Main Integration Module

Multi-Asset Multi-Agent Reinforcement Learning for Portfolio Management

Integrates all components:
- GNN-based SRL for security selection
- RNN-based SRL for interest rate modeling
- Intra-Asset RL for security allocation
- Inter-Asset RL for asset allocation
- Portfolio construction and execution
"""

import torch
import numpy as np
from typing import Dict, List, Tuple, Optional
from pathlib import Path
import logging
from tqdm import tqdm

from .data import DataLoader, DataPreprocessor
from .models import (
    GNNBasedSRL,
    RNNBasedSRL,
    IntraAssetRL,
    InterAssetRL
)
from .portfolio import PortfolioManager, TradingEnvironment

logger = logging.getLogger(__name__)


class MAMAFramework:
    """
    MAMA: Multi-Asset Multi-Agent RL Framework for Portfolio Management
    
    Main framework class that orchestrates:
    1. Data loading and preprocessing
    2. Security selection and allocation (Intra-Asset RL)
    3. Asset allocation (Inter-Asset RL)
    4. Portfolio construction and execution
    """
    
    def __init__(
        self,
        config: Dict,
        device: str = 'cuda'
    ):
        """
        Initialize MAMA framework.
        
        Args:
            config: Configuration dictionary
            device: Device (cuda/cpu)
        """
        self.config = config
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')
        
        logger.info(f"Initializing MAMA Framework on {self.device}")
        
        # Data components
        self.data_loader = None
        self.preprocessor = None
        
        # Model components
        self.gnn_srls: Dict[str, GNNBasedSRL] = {}
        self.rnn_srl_nc = None
        self.rnn_srl_c = None
        self.intra_asset_agents: Dict[str, IntraAssetRL] = {}
        self.inter_asset_agent = None
        
        # Portfolio manager
        self.portfolio_manager = None
        
        # Tracking
        self.training_history = []
        self.testing_results = []
        
    def setup_data(self):
        """Load and preprocess data."""
        data_config = self.config.get('data', {})
        
        # Initialize data loader
        self.data_loader = DataLoader(
            stocks=data_config.get('stocks', {}).get('securities'),
            bonds=data_config.get('bonds', {}).get('etfs'),
            commodities=data_config.get('commodities', {}).get('securities'),
            treasuries=data_config.get('bonds', {}).get('treasuries'),
            start_date=data_config.get('start_date', '2015-01-01'),
            end_date=data_config.get('end_date', '2024-12-31')
        )
        
        logger.info("Loading market data...")
        self.data_loader.load_all_data()
        
        # Initialize preprocessor
        self.preprocessor = DataPreprocessor(
            window_size=data_config.get('sliding_window', 20),
            use_robust_scale=data_config.get('robust_scale', True)
        )
        
    def setup_models(self):
        """Initialize all model components."""
        gnn_config = self.config.get('gnn_srl', {})
        rnn_config = self.config.get('rnn_srl', {})
        intra_config = self.config.get('intra_asset_rl', {})
        inter_config = self.config.get('inter_asset_rl', {})
        
        # Create GNN-SRL for each asset class
        for asset_class in ['stocks', 'bonds', 'commodities']:
            num_securities = len(self.data_loader.data.get(asset_class, {}))
            
            if num_securities > 0:
                self.gnn_srls[asset_class] = GNNBasedSRL(
                    input_dim=5,
                    hidden_dim=gnn_config.get('hidden_dim', 64),
                    output_dim=gnn_config.get('output_dim', 32),
                    gru_layers=gnn_config.get('gru_layers', 1),
                    gat_layers=2 if num_securities > 50 else 1,
                    hconv_layers=2 if num_securities > 50 else 1,
                    dropout=gnn_config.get('dropout', 0.1),
                    ewc_lambda=gnn_config.get('ewc_lambda', 1000)
                ).to(self.device)
                
                logger.info(f"Created GNN-SRL for {asset_class}: {num_securities} securities")
                
        # Create RNN-SRL for treasuries (non-continual and continual)
        num_treasuries = len(self.data_loader.data.get('treasuries', {}))
        
        self.rnn_srl_nc = RNNBasedSRL(
            input_dim=5,
            hidden_dim=rnn_config.get('hidden_dim', 64),
            output_dim=rnn_config.get('output_dim', 32),
            num_securities=num_treasuries,
            num_layers=rnn_config.get('gru_layers', 1),
            dropout=rnn_config.get('dropout', 0.1)
        ).to(self.device)
        
        self.rnn_srl_c = RNNBasedSRL(
            input_dim=5,
            hidden_dim=rnn_config.get('hidden_dim', 64),
            output_dim=rnn_config.get('output_dim', 32),
            num_securities=num_treasuries,
            num_layers=rnn_config.get('gru_layers', 1),
            dropout=rnn_config.get('dropout', 0.1),
            ewc_lambda=inter_config.get('ewc_lambda', 1000)
        ).to(self.device)
        
        logger.info(f"Created RNN-SRL for {num_treasuries} treasuries")
        
        # Create Intra-Asset RL agents
        for asset_class, gnn_srl in self.gnn_srls.items():
            num_securities = len(self.data_loader.data.get(asset_class, {}))
            
            self.intra_asset_agents[asset_class] = IntraAssetRL(
                gnn_srl=gnn_srl,
                num_securities=num_securities,
                hidden_dims=intra_config.get('actor_hidden_dims', [256, 128]),
                actor_lr=intra_config.get('actor_lr', 3e-4),
                critic_lr=intra_config.get('critic_lr', 3e-4),
                gamma=intra_config.get('gamma', 0.99),
                tau=intra_config.get('tau', 0.005),
                exploration_noise=intra_config.get('exploration_noise', 0.1),
                policy_noise=intra_config.get('policy_noise', 0.2),
                noise_clip=intra_config.get('noise_clip', 0.5),
                delay_alpha=intra_config.get('delay_alpha', 3),
                delay_beta=intra_config.get('delay_beta', 2),
                device=str(self.device)
            )
            
        logger.info(f"Created {len(self.intra_asset_agents)} Intra-Asset RL agents")
        
        # Create Inter-Asset RL agent
        gnn_state_dim = gnn_config.get('output_dim', 32)
        rnn_state_dim = rnn_config.get('output_dim', 32)
        
        self.inter_asset_agent = InterAssetRL(
            gnn_srls=self.gnn_srls,
            rnn_srl_nc=self.rnn_srl_nc,
            rnn_srl_c=self.rnn_srl_c,
            gnn_state_dim=gnn_state_dim,
            rnn_state_dim=rnn_state_dim,
            hidden_dims=inter_config.get('actor_hidden_dims', [256, 128]),
            actor_lr=inter_config.get('actor_lr', 3e-4),
            critic_lr=inter_config.get('critic_lr', 3e-4),
            gamma=inter_config.get('gamma', 0.99),
            tau=inter_config.get('tau', 0.005),
            exploration_noise=inter_config.get('exploration_noise', 0.1),
            policy_noise=inter_config.get('policy_noise', 0.2),
            noise_clip=inter_config.get('noise_clip', 0.5),
            delay_alpha=inter_config.get('delay_alpha', 3),
            delay_beta=inter_config.get('delay_beta', 2),
            ewc_lambda=inter_config.get('ewc_lambda', 1000),
            device=str(self.device)
        )
        
        logger.info("Created Inter-Asset RL agent")
        
        # Portfolio manager
        portfolio_config = self.config.get('portfolio', {})
        self.portfolio_manager = PortfolioManager(
            initial_balance=portfolio_config.get('initial_balance', 10000),
            transaction_cost=portfolio_config.get('transaction_cost', 0.001)
        )
        
    def pretrain_gnn_srls(
        self,
        train_dates,
        epochs: int = 50
    ):
        """
        Pretrain GNN-SRLs for security selection.
        
        Args:
            train_dates: Training dates
            epochs: Number of epochs
        """
        logger.info("Pretraining GNN-SRLs...")
        
        for asset_class, gnn_srl in self.gnn_srls.items():
            logger.info(f"Pretraining {asset_class} GNN-SRL...")
            
            gnn_srl.train()
            optimizer = torch.optim.Adam(gnn_srl.parameters(), lr=1e-4)
            
            # Prepare data
            features, tickers = self.preprocessor.prepare_asset_class_data(
                self.data_loader.data[asset_class],
                asset_class,
                train_dates,
                fit=True
            )
            
            # Get close prices for computing returns
            close_df = self.data_loader.get_aligned_data(asset_class, 'close')
            close_df = close_df.loc[close_df.index.intersection(train_dates)]
            returns = close_df.pct_change().shift(-1).fillna(0)
            
            for epoch in tqdm(range(epochs), desc=f"Pretraining {asset_class}"):
                epoch_loss = 0
                num_batches = 0
                
                for t in range(features.shape[1] - 1):
                    # Get features and returns for time t
                    x = torch.FloatTensor(features[:, t]).to(self.device)
                    
                    if t < len(returns):
                        y = torch.FloatTensor(returns.iloc[t].values).to(self.device)
                    else:
                        continue
                        
                    optimizer.zero_grad()
                    
                    output = gnn_srl(x)
                    rankings = output['avg_rankings']
                    
                    # Ranking loss
                    loss = gnn_srl.compute_ranking_loss(rankings, y)
                    
                    loss.backward()
                    optimizer.step()
                    
                    epoch_loss += loss.item()
                    num_batches += 1
                    
                if num_batches > 0:
                    avg_loss = epoch_loss / num_batches
                    
            gnn_srl.eval()
            logger.info(f"Pretrained {asset_class} GNN-SRL")
            
    def train_epoch(
        self,
        env: TradingEnvironment,
        epoch: int,
        explore: bool = True
    ) -> Dict:
        """
        Train for one epoch.
        
        Args:
            env: Trading environment
            epoch: Current epoch
            explore: Whether to explore
            
        Returns:
            Dictionary of metrics
        """
        obs = env.reset()
        total_rewards = {
            'inter_asset': 0,
            'intra_stocks': 0,
            'intra_bonds': 0,
            'intra_commodities': 0
        }
        
        losses = {
            'intra_actor': [],
            'intra_critic': [],
            'inter_actor': [],
            'inter_critic': []
        }
        
        for step in range(env.num_steps):
            # Get states and actions for each asset class
            intra_states = {}
            intra_masks = {}
            intra_actions = {}
            selected_securities = {}
            
            for asset_class, agent in self.intra_asset_agents.items():
                if asset_class in obs:
                    features = torch.FloatTensor(obs[asset_class]).to(self.device)
                    
                    state, mask, selected = agent.get_state_and_mask(features)
                    action = agent.select_action(state, mask, explore)
                    
                    intra_states[asset_class] = state
                    intra_masks[asset_class] = mask
                    intra_actions[asset_class] = action
                    
                    # Map indices to ticker names
                    tickers = self.data_loader.data[asset_class]
                    ticker_list = list(tickers.keys())
                    selected_securities[asset_class] = [
                        ticker_list[i] for i in selected.cpu().numpy()
                        if i < len(ticker_list)
                    ]
                    
            # Get inter-asset actions
            gnn_states = torch.cat(list(intra_states.values()), dim=-1)
            treasury_features = torch.FloatTensor(
                obs.get('treasuries', np.zeros((6, 20, 5)))
            ).to(self.device)
            
            nc_action, c_action = self.inter_asset_agent.select_action(
                gnn_states, treasury_features, explore
            )
            inter_action = self.inter_asset_agent.aggregate_actions(nc_action, c_action)
            
            # Execute step
            next_obs, rewards, done, info = env.step(
                inter_action,
                intra_actions,
                selected_securities
            )
            
            # Store transitions
            for asset_class, agent in self.intra_asset_agents.items():
                if asset_class in intra_states:
                    state = intra_states[asset_class].cpu().numpy()
                    next_state = state  # Simplified - should get next state
                    action = intra_actions[asset_class]
                    reward = rewards.get(f'intra_{asset_class}', 0)
                    
                    agent.replay_buffer.push(state, action, reward, next_state, done)
                    
            # Inter-asset transition
            inter_state = gnn_states.cpu().numpy()
            inter_reward = rewards.get('inter_asset', 0)
            
            self.inter_asset_agent.replay_buffer.push(
                inter_state, inter_action, inter_reward, inter_state, done
            )
            
            # Training steps
            for asset_class, agent in self.intra_asset_agents.items():
                agent.current_epoch = epoch
                step_losses = agent.train_step()
                
                if 'actor_loss' in step_losses:
                    losses['intra_actor'].append(step_losses['actor_loss'])
                if 'critic_loss' in step_losses:
                    losses['intra_critic'].append(step_losses['critic_loss'])
                    
            self.inter_asset_agent.current_epoch = epoch
            inter_losses = self.inter_asset_agent.train_step()
            
            if 'nc_actor_loss' in inter_losses:
                losses['inter_actor'].append(inter_losses['nc_actor_loss'])
            if 'nc_critic_loss' in inter_losses:
                losses['inter_critic'].append(inter_losses['nc_critic_loss'])
                
            # Accumulate rewards
            for key in total_rewards:
                if key in rewards:
                    total_rewards[key] += rewards[key]
                    
            obs = next_obs
            
            if done:
                break
                
        metrics = info.get('metrics', {})
        metrics['rewards'] = total_rewards
        metrics['losses'] = {k: np.mean(v) if v else 0 for k, v in losses.items()}
        
        return metrics
    
    def test(
        self,
        env: TradingEnvironment
    ) -> Dict:
        """
        Test the trained model.
        
        Args:
            env: Trading environment
            
        Returns:
            Dictionary of metrics
        """
        obs = env.reset()
        
        while True:
            # Get states and actions (no exploration)
            intra_states = {}
            intra_actions = {}
            selected_securities = {}
            
            for asset_class, agent in self.intra_asset_agents.items():
                if asset_class in obs:
                    features = torch.FloatTensor(obs[asset_class]).to(self.device)
                    
                    state, mask, selected = agent.get_state_and_mask(features)
                    action = agent.select_action(state, mask, explore=False)
                    
                    intra_states[asset_class] = state
                    intra_actions[asset_class] = action
                    
                    tickers = self.data_loader.data[asset_class]
                    ticker_list = list(tickers.keys())
                    selected_securities[asset_class] = [
                        ticker_list[i] for i in selected.cpu().numpy()
                        if i < len(ticker_list)
                    ]
                    
            # Get inter-asset actions
            gnn_states = torch.cat(list(intra_states.values()), dim=-1)
            treasury_features = torch.FloatTensor(
                obs.get('treasuries', np.zeros((6, 20, 5)))
            ).to(self.device)
            
            nc_action, c_action = self.inter_asset_agent.select_action(
                gnn_states, treasury_features, explore=False
            )
            inter_action = self.inter_asset_agent.aggregate_actions(nc_action, c_action)
            
            # Execute step
            obs, rewards, done, info = env.step(
                inter_action,
                intra_actions,
                selected_securities
            )
            
            if done:
                break
                
        return info.get('metrics', {})
    
    def run_walk_forward(
        self,
        num_phases: int = 8,
        train_epochs: int = 100
    ) -> List[Dict]:
        """
        Run walk-forward testing.
        
        Args:
            num_phases: Number of testing phases
            train_epochs: Training epochs per phase
            
        Returns:
            List of results per phase
        """
        results = []
        
        # Get walk-forward splits
        splits = self.data_loader.get_walk_forward_splits(num_phases)
        
        for phase, (train_dates, test_dates) in enumerate(splits):
            logger.info(f"\n{'='*50}")
            logger.info(f"Phase {phase + 1}/{len(splits)}")
            logger.info(f"Train: {train_dates[0]} - {train_dates[-1]}")
            logger.info(f"Test: {test_dates[0]} - {test_dates[-1]}")
            logger.info(f"{'='*50}")
            
            # Pretrain GNN-SRLs on training data
            self.pretrain_gnn_srls(train_dates, epochs=50)
            
            # TODO: Create training environment and train
            # TODO: Create testing environment and test
            
            phase_result = {
                'phase': phase + 1,
                'train_dates': (str(train_dates[0]), str(train_dates[-1])),
                'test_dates': (str(test_dates[0]), str(test_dates[-1])),
                # Add metrics here
            }
            
            results.append(phase_result)
            
        return results
    
    def save(self, path: str):
        """Save model checkpoints."""
        save_path = Path(path)
        save_path.mkdir(parents=True, exist_ok=True)
        
        # Save GNN-SRLs
        for asset_class, gnn_srl in self.gnn_srls.items():
            torch.save(
                gnn_srl.state_dict(),
                save_path / f'gnn_srl_{asset_class}.pt'
            )
            
        # Save RNN-SRLs
        torch.save(self.rnn_srl_nc.state_dict(), save_path / 'rnn_srl_nc.pt')
        torch.save(self.rnn_srl_c.state_dict(), save_path / 'rnn_srl_c.pt')
        
        # Save agents
        for asset_class, agent in self.intra_asset_agents.items():
            agent.save(str(save_path / f'intra_agent_{asset_class}.pt'))
            
        self.inter_asset_agent.save(str(save_path / 'inter_agent.pt'))
        
        logger.info(f"Saved models to {path}")
        
    def load(self, path: str):
        """Load model checkpoints."""
        load_path = Path(path)
        
        # Load GNN-SRLs
        for asset_class, gnn_srl in self.gnn_srls.items():
            gnn_srl.load_state_dict(
                torch.load(load_path / f'gnn_srl_{asset_class}.pt')
            )
            
        # Load RNN-SRLs
        self.rnn_srl_nc.load_state_dict(
            torch.load(load_path / 'rnn_srl_nc.pt')
        )
        self.rnn_srl_c.load_state_dict(
            torch.load(load_path / 'rnn_srl_c.pt')
        )
        
        # Load agents
        for asset_class, agent in self.intra_asset_agents.items():
            agent.load(str(load_path / f'intra_agent_{asset_class}.pt'))
            
        self.inter_asset_agent.load(str(load_path / 'inter_agent.pt'))
        
        logger.info(f"Loaded models from {path}")

