"""
Trading Environment for MAMA Framework

Provides a gym-like environment for training and testing the RL agents.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional
import logging

from .portfolio_manager import PortfolioManager

logger = logging.getLogger(__name__)


class TradingEnvironment:
    """
    Trading environment for MAMA framework.
    
    Provides state observations, executes actions, and computes rewards.
    """
    
    def __init__(
        self,
        prices_data: Dict[str, pd.DataFrame],
        features_data: Dict[str, np.ndarray],
        tickers: Dict[str, List[str]],
        initial_balance: float = 10000,
        transaction_cost: float = 0.001,
        window_size: int = 20
    ):
        """
        Initialize trading environment.
        
        Args:
            prices_data: Dictionary of price DataFrames per asset class
            features_data: Preprocessed features per asset class
            tickers: Ticker lists per asset class
            initial_balance: Initial portfolio balance
            transaction_cost: Transaction cost rate
            window_size: Sliding window size
        """
        self.prices_data = prices_data
        self.features_data = features_data
        self.tickers = tickers
        self.window_size = window_size
        
        # Determine common dates
        self.dates = self._get_common_dates()
        self.num_steps = len(self.dates) - window_size - 1
        
        # Portfolio manager
        self.portfolio_manager = PortfolioManager(
            initial_balance=initial_balance,
            transaction_cost=transaction_cost
        )
        
        # Current step
        self.current_step = 0
        self.done = False
        
    def _get_common_dates(self) -> pd.DatetimeIndex:
        """Get dates common to all asset classes."""
        all_dates = []
        
        for asset_class, df in self.prices_data.items():
            all_dates.append(set(df.index))
            
        common = set.intersection(*all_dates)
        return pd.DatetimeIndex(sorted(common))
    
    def reset(self) -> Dict[str, np.ndarray]:
        """
        Reset environment.
        
        Returns:
            Initial observation
        """
        self.current_step = 0
        self.done = False
        self.portfolio_manager.reset()
        
        return self._get_observation()
    
    def _get_observation(self) -> Dict[str, np.ndarray]:
        """
        Get current observation.
        
        Returns:
            Dictionary of features per asset class
        """
        obs = {}
        t = self.current_step
        
        for asset_class, features in self.features_data.items():
            # features shape: (num_securities, num_windows, window_size, num_features)
            if t < features.shape[1]:
                obs[asset_class] = features[:, t]  # (num_securities, window_size, num_features)
                
        return obs
    
    def _get_prices(self, date: pd.Timestamp) -> Dict[str, float]:
        """Get prices for all securities at given date."""
        prices = {}
        
        for asset_class, df in self.prices_data.items():
            if date in df.index:
                for ticker in df.columns:
                    prices[ticker] = df.loc[date, ticker]
                    
        return prices
    
    def step(
        self,
        inter_asset_action: np.ndarray,
        intra_asset_actions: Dict[str, np.ndarray],
        selected_securities: Dict[str, List[str]]
    ) -> Tuple[Dict, Dict, bool, Dict]:
        """
        Execute one environment step.
        
        Args:
            inter_asset_action: Asset allocation action
            intra_asset_actions: Security allocation per asset class
            selected_securities: Selected securities per asset class
            
        Returns:
            Tuple of (observation, rewards, done, info)
        """
        if self.done:
            return self._get_observation(), {}, True, {}
            
        # Current date
        date_idx = self.current_step + self.window_size
        current_date = self.dates[date_idx]
        
        # Get prices
        prices = self._get_prices(current_date)
        
        # Construct and execute portfolio
        target_ratios = self.portfolio_manager.construct_portfolio(
            inter_asset_action,
            intra_asset_actions,
            selected_securities
        )
        
        trades = self.portfolio_manager.execute_trades(target_ratios, prices)
        
        # Move to next step
        self.current_step += 1
        
        if self.current_step >= self.num_steps:
            self.done = True
            
        # Get next prices and update state
        if not self.done:
            next_date = self.dates[self.current_step + self.window_size]
            next_prices = self._get_prices(next_date)
        else:
            next_prices = prices
            
        metrics = self.portfolio_manager.update_state(next_prices)
        
        # Compute rewards
        rewards = self._compute_rewards(metrics, prices, next_prices, selected_securities)
        
        # Get next observation
        obs = self._get_observation()
        
        info = {
            'metrics': metrics,
            'trades': trades,
            'date': current_date
        }
        
        return obs, rewards, self.done, info
    
    def _compute_rewards(
        self,
        metrics: Dict,
        prices: Dict,
        next_prices: Dict,
        selected_securities: Dict[str, List[str]]
    ) -> Dict[str, float]:
        """
        Compute rewards for each component.
        
        Returns:
            Dictionary of rewards
        """
        rewards = {}
        
        # Inter-asset reward: Calmar ratio
        rewards['inter_asset'] = metrics.get('calmar_ratio', 0)
        
        # Intra-asset rewards: Log return per asset class
        for asset_class, securities in selected_securities.items():
            returns = []
            for security in securities:
                if security in prices and security in next_prices:
                    if prices[security] > 0:
                        ret = (next_prices[security] - prices[security]) / prices[security]
                        returns.append(ret)
                        
            if returns:
                avg_return = np.mean(returns)
                rewards[f'intra_{asset_class}'] = np.log(1 + avg_return) if avg_return > -1 else -10
                
        return rewards
    
    def get_forward_returns(
        self,
        asset_class: str,
        horizon: int = 1
    ) -> np.ndarray:
        """
        Get forward returns for computing expert actions.
        
        Args:
            asset_class: Asset class name
            horizon: Forward horizon
            
        Returns:
            Forward returns array
        """
        date_idx = self.current_step + self.window_size
        current_date = self.dates[date_idx]
        
        if date_idx + horizon >= len(self.dates):
            return np.zeros(len(self.tickers.get(asset_class, [])))
            
        future_date = self.dates[date_idx + horizon]
        
        returns = []
        df = self.prices_data.get(asset_class)
        
        if df is None:
            return np.zeros(len(self.tickers.get(asset_class, [])))
            
        for ticker in self.tickers.get(asset_class, []):
            if ticker in df.columns:
                if current_date in df.index and future_date in df.index:
                    current_price = df.loc[current_date, ticker]
                    future_price = df.loc[future_date, ticker]
                    
                    if current_price > 0:
                        ret = (future_price - current_price) / current_price
                    else:
                        ret = 0
                else:
                    ret = 0
            else:
                ret = 0
            returns.append(ret)
            
        return np.array(returns)
    
    def render(self) -> str:
        """
        Render current state as string.
        
        Returns:
            State description
        """
        state = self.portfolio_manager.get_state()
        
        date_idx = self.current_step + self.window_size
        current_date = self.dates[date_idx] if date_idx < len(self.dates) else "N/A"
        
        prices = self._get_prices(current_date) if date_idx < len(self.dates) else {}
        value = self.portfolio_manager.portfolio.total_value(prices)
        
        lines = [
            f"Step: {self.current_step}/{self.num_steps}",
            f"Date: {current_date}",
            f"Portfolio Value: ${value:,.2f}",
            f"Cash: ${state['cash']:,.2f}",
            f"Holdings: {len(state['holdings'])} positions"
        ]
        
        return "\n".join(lines)

