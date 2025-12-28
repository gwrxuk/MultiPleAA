"""
Portfolio Construction and Execution Module

Implements Algorithm 4: Portfolio Construction Algorithm
Combines intra-asset and inter-asset actions to construct and execute portfolio.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass, field
import logging

logger = logging.getLogger(__name__)


@dataclass
class Portfolio:
    """
    Represents a portfolio state.
    """
    # Holdings: security -> number of shares
    holdings: Dict[str, float] = field(default_factory=dict)
    
    # Cash balance
    cash: float = 10000.0
    
    # Transaction history
    transactions: List[Dict] = field(default_factory=list)
    
    # Value history
    value_history: List[float] = field(default_factory=list)
    
    def total_value(self, prices: Dict[str, float]) -> float:
        """
        Calculate total portfolio value.
        
        Args:
            prices: Current prices for each security
            
        Returns:
            Total portfolio value
        """
        value = self.cash
        
        for security, shares in self.holdings.items():
            if security in prices:
                value += shares * prices[security]
                
        return value
    
    def get_weights(self, prices: Dict[str, float]) -> Dict[str, float]:
        """
        Get current portfolio weights.
        
        Args:
            prices: Current prices
            
        Returns:
            Dictionary of security -> weight
        """
        total = self.total_value(prices)
        if total == 0:
            return {}
            
        weights = {}
        
        for security, shares in self.holdings.items():
            if security in prices:
                weights[security] = (shares * prices[security]) / total
                
        weights['cash'] = self.cash / total
        
        return weights


class PortfolioManager:
    """
    Manages portfolio construction and execution.
    
    Implements Algorithm 4 from the paper.
    """
    
    def __init__(
        self,
        initial_balance: float = 10000,
        transaction_cost: float = 0.001,
        asset_classes: List[str] = ['stocks', 'bonds', 'commodities']
    ):
        """
        Initialize portfolio manager.
        
        Args:
            initial_balance: Initial cash balance
            transaction_cost: Transaction cost rate (ξ)
            asset_classes: List of asset classes
        """
        self.initial_balance = initial_balance
        self.transaction_cost = transaction_cost
        self.asset_classes = asset_classes
        
        self.portfolio = Portfolio(cash=initial_balance)
        self.portfolio.value_history.append(initial_balance)
        
        # Track peak value for MDD calculation
        self.peak_value = initial_balance
        self.max_drawdown = 0.0
        
    def aggregate_inter_asset_actions(
        self,
        nc_action: np.ndarray,
        c_action: np.ndarray
    ) -> np.ndarray:
        """
        Aggregate non-continual and continual inter-asset actions.
        
        Args:
            nc_action: Non-continual action
            c_action: Continual action
            
        Returns:
            Aggregated action
        """
        return (nc_action + c_action) / 2
    
    def construct_portfolio(
        self,
        inter_asset_action: np.ndarray,
        intra_asset_actions: Dict[str, np.ndarray],
        selected_securities: Dict[str, List[str]]
    ) -> Dict[str, float]:
        """
        Construct portfolio by computing final investment ratios.
        
        Implements Algorithm 4 from the paper.
        
        Args:
            inter_asset_action: Asset class allocation [stocks, bonds, commodities, cash]
            intra_asset_actions: Security allocation per asset class
            selected_securities: Selected securities per asset class
            
        Returns:
            Dictionary mapping security to final investment ratio
        """
        portfolio_ratios = {}
        
        # Map indices to asset classes
        asset_indices = {
            'stocks': 0,
            'bonds': 1,
            'commodities': 2,
            'cash': 3
        }
        
        for asset_class in self.asset_classes:
            if asset_class not in intra_asset_actions:
                continue
                
            asset_idx = asset_indices[asset_class]
            asset_weight = inter_asset_action[asset_idx]
            
            securities = selected_securities.get(asset_class, [])
            intra_action = intra_asset_actions[asset_class]
            
            for i, security in enumerate(securities):
                if i < len(intra_action):
                    # Final investment ratio = intra-asset ratio * inter-asset ratio
                    final_ratio = intra_action[i] * asset_weight
                    portfolio_ratios[security] = final_ratio
                    
        # Normalize to ensure sum <= 1
        total = sum(portfolio_ratios.values())
        if total > 1:
            for security in portfolio_ratios:
                portfolio_ratios[security] /= total
                
        return portfolio_ratios
    
    def execute_trades(
        self,
        target_ratios: Dict[str, float],
        prices: Dict[str, float]
    ) -> Dict[str, Dict]:
        """
        Execute trades to achieve target portfolio ratios.
        
        Args:
            target_ratios: Target investment ratios
            prices: Current security prices
            
        Returns:
            Dictionary of executed trades
        """
        trades = {}
        current_value = self.portfolio.total_value(prices)
        
        if current_value <= 0:
            return trades
            
        # Calculate target positions
        target_positions = {}
        for security, ratio in target_ratios.items():
            if security in prices and prices[security] > 0:
                target_value = current_value * ratio
                target_shares = target_value / prices[security]
                target_positions[security] = target_shares
                
        # Sell positions not in target
        for security in list(self.portfolio.holdings.keys()):
            if security not in target_positions:
                shares = self.portfolio.holdings[security]
                if shares > 0 and security in prices:
                    # Sell all
                    proceeds = shares * prices[security] * (1 - self.transaction_cost)
                    self.portfolio.cash += proceeds
                    trades[security] = {
                        'action': 'sell',
                        'shares': shares,
                        'price': prices[security],
                        'value': proceeds
                    }
                    del self.portfolio.holdings[security]
                    
        # Adjust existing positions and buy new ones
        for security, target_shares in target_positions.items():
            current_shares = self.portfolio.holdings.get(security, 0)
            diff = target_shares - current_shares
            
            if abs(diff) < 0.01:  # Skip tiny adjustments
                continue
                
            if diff > 0:
                # Buy
                cost = diff * prices[security] * (1 + self.transaction_cost)
                if cost <= self.portfolio.cash:
                    self.portfolio.cash -= cost
                    self.portfolio.holdings[security] = target_shares
                    trades[security] = {
                        'action': 'buy',
                        'shares': diff,
                        'price': prices[security],
                        'value': cost
                    }
            else:
                # Sell
                sell_shares = abs(diff)
                proceeds = sell_shares * prices[security] * (1 - self.transaction_cost)
                self.portfolio.cash += proceeds
                self.portfolio.holdings[security] = target_shares
                trades[security] = {
                    'action': 'sell',
                    'shares': sell_shares,
                    'price': prices[security],
                    'value': proceeds
                }
                
        # Record transaction
        self.portfolio.transactions.append({
            'trades': trades,
            'target_ratios': target_ratios.copy()
        })
        
        return trades
    
    def update_state(self, prices: Dict[str, float]) -> Dict[str, float]:
        """
        Update portfolio state after market close.
        
        Args:
            prices: Current prices
            
        Returns:
            Dictionary with portfolio metrics
        """
        current_value = self.portfolio.total_value(prices)
        self.portfolio.value_history.append(current_value)
        
        # Update peak and MDD
        if current_value > self.peak_value:
            self.peak_value = current_value
            
        drawdown = (self.peak_value - current_value) / self.peak_value
        self.max_drawdown = max(self.max_drawdown, drawdown)
        
        # Calculate metrics
        num_days = len(self.portfolio.value_history) - 1
        
        if num_days > 0:
            total_return = (current_value - self.initial_balance) / self.initial_balance
            
            # Annualized return (CAGR)
            years = num_days / 252
            if years > 0:
                cagr = (current_value / self.initial_balance) ** (1 / years) - 1
            else:
                cagr = total_return
                
            # Sharpe ratio (simplified)
            returns = np.diff(self.portfolio.value_history) / np.array(self.portfolio.value_history[:-1])
            if len(returns) > 1:
                sharpe = np.mean(returns) / (np.std(returns) + 1e-8) * np.sqrt(252)
            else:
                sharpe = 0
                
            # Calmar ratio
            if self.max_drawdown > 0:
                calmar = cagr / self.max_drawdown
            else:
                calmar = cagr
        else:
            total_return = 0
            cagr = 0
            sharpe = 0
            calmar = 0
            
        return {
            'portfolio_value': current_value,
            'total_return': total_return,
            'cagr': cagr,
            'max_drawdown': self.max_drawdown,
            'sharpe_ratio': sharpe,
            'calmar_ratio': calmar
        }
    
    def reset(self):
        """Reset portfolio to initial state."""
        self.portfolio = Portfolio(cash=self.initial_balance)
        self.portfolio.value_history.append(self.initial_balance)
        self.peak_value = self.initial_balance
        self.max_drawdown = 0.0
        
    def get_state(self) -> Dict:
        """Get current portfolio state."""
        return {
            'holdings': self.portfolio.holdings.copy(),
            'cash': self.portfolio.cash,
            'num_transactions': len(self.portfolio.transactions)
        }

