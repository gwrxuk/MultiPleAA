"""
Evaluation Metrics Module

Implements portfolio performance metrics:
- Return Rate
- CAGR (Compounded Annual Growth Rate)
- Sharpe Ratio
- Maximum Drawdown (MDD)
- Calmar Ratio
"""

import numpy as np
from typing import List, Tuple


def compute_cagr(
    final_value: float,
    initial_value: float,
    num_days: int,
    trading_days_per_year: int = 252
) -> float:
    """
    Compute Compounded Annual Growth Rate.
    
    CAGR = (PV_end / PV_0) ^ (1 / years) - 1
    
    Args:
        final_value: Final portfolio value
        initial_value: Initial portfolio value
        num_days: Number of trading days
        trading_days_per_year: Trading days per year (default 252)
        
    Returns:
        CAGR as a decimal
    """
    if initial_value <= 0 or num_days <= 0:
        return 0.0
        
    years = num_days / trading_days_per_year
    
    if years > 0:
        cagr = (final_value / initial_value) ** (1 / years) - 1
    else:
        cagr = 0.0
        
    return cagr


def compute_sharpe(
    returns: np.ndarray,
    risk_free_rate: float = 0.02,
    trading_days_per_year: int = 252
) -> float:
    """
    Compute Sharpe Ratio.
    
    SR = E[R] / σ[R]
    
    Args:
        returns: Array of daily returns
        risk_free_rate: Annual risk-free rate (default 2%)
        trading_days_per_year: Trading days per year
        
    Returns:
        Sharpe ratio
    """
    if len(returns) < 2:
        return 0.0
        
    # Daily risk-free rate
    daily_rf = risk_free_rate / trading_days_per_year
    
    # Excess returns
    excess_returns = returns - daily_rf
    
    # Sharpe ratio (annualized)
    mean_excess = np.mean(excess_returns)
    std_excess = np.std(excess_returns)
    
    if std_excess > 0:
        sharpe = (mean_excess / std_excess) * np.sqrt(trading_days_per_year)
    else:
        sharpe = 0.0
        
    return sharpe


def compute_mdd(values: np.ndarray) -> float:
    """
    Compute Maximum Drawdown.
    
    MDD = max(τ∈(0,T)) [max(t∈(0,τ)) PV_t - PV_τ] / max(t∈(0,τ)) PV_t
    
    Args:
        values: Array of portfolio values
        
    Returns:
        Maximum drawdown as a decimal
    """
    if len(values) < 2:
        return 0.0
        
    # Compute running maximum
    running_max = np.maximum.accumulate(values)
    
    # Compute drawdowns
    drawdowns = (running_max - values) / running_max
    
    # Maximum drawdown
    mdd = np.max(drawdowns)
    
    return mdd


def compute_calmar(
    cagr: float,
    mdd: float
) -> float:
    """
    Compute Calmar Ratio.
    
    Calmar = CAGR / MDD
    
    Args:
        cagr: Compounded Annual Growth Rate
        mdd: Maximum Drawdown
        
    Returns:
        Calmar ratio
    """
    if mdd > 0:
        return cagr / mdd
    else:
        return cagr if cagr > 0 else 0.0


def compute_return_rate(
    final_value: float,
    initial_value: float
) -> float:
    """
    Compute simple return rate.
    
    Args:
        final_value: Final portfolio value
        initial_value: Initial portfolio value
        
    Returns:
        Return rate as a decimal
    """
    if initial_value <= 0:
        return 0.0
        
    return (final_value - initial_value) / initial_value


def compute_metrics(
    portfolio_values: np.ndarray,
    initial_value: float = 10000,
    risk_free_rate: float = 0.02,
    trading_days_per_year: int = 252
) -> dict:
    """
    Compute all portfolio metrics.
    
    Args:
        portfolio_values: Array of daily portfolio values
        initial_value: Initial portfolio value
        risk_free_rate: Annual risk-free rate
        trading_days_per_year: Trading days per year
        
    Returns:
        Dictionary of metrics
    """
    if len(portfolio_values) < 2:
        return {
            'return_rate': 0.0,
            'cagr': 0.0,
            'sharpe_ratio': 0.0,
            'max_drawdown': 0.0,
            'calmar_ratio': 0.0,
            'final_value': initial_value
        }
        
    final_value = portfolio_values[-1]
    num_days = len(portfolio_values) - 1
    
    # Compute daily returns
    returns = np.diff(portfolio_values) / portfolio_values[:-1]
    
    # Compute metrics
    return_rate = compute_return_rate(final_value, initial_value)
    cagr = compute_cagr(final_value, initial_value, num_days, trading_days_per_year)
    sharpe = compute_sharpe(returns, risk_free_rate, trading_days_per_year)
    mdd = compute_mdd(portfolio_values)
    calmar = compute_calmar(cagr, mdd)
    
    return {
        'return_rate': return_rate,
        'cagr': cagr,
        'sharpe_ratio': sharpe,
        'max_drawdown': mdd,
        'calmar_ratio': calmar,
        'final_value': final_value
    }

