"""
Visualization Module

Provides plotting functions for portfolio analysis.
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from typing import List, Dict, Optional
from datetime import datetime
import pandas as pd


def plot_portfolio_value(
    values: np.ndarray,
    dates: Optional[List] = None,
    benchmark_values: Optional[np.ndarray] = None,
    benchmark_name: str = 'Benchmark',
    title: str = 'Portfolio Value Over Time',
    save_path: Optional[str] = None
):
    """
    Plot portfolio value over time.
    
    Args:
        values: Array of portfolio values
        dates: Optional list of dates
        benchmark_values: Optional benchmark values
        benchmark_name: Name for benchmark
        title: Plot title
        save_path: Path to save figure
    """
    fig, ax = plt.subplots(figsize=(12, 6))
    
    if dates is not None:
        x = dates
    else:
        x = np.arange(len(values))
        
    ax.plot(x, values, label='MAMA Portfolio', linewidth=2, color='#2E86AB')
    
    if benchmark_values is not None:
        ax.plot(x, benchmark_values, label=benchmark_name, 
                linewidth=1.5, linestyle='--', color='#A23B72')
                
    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.set_xlabel('Date' if dates is not None else 'Trading Day')
    ax.set_ylabel('Portfolio Value ($)')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    if dates is not None:
        ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
        ax.xaxis.set_major_locator(mdates.MonthLocator(interval=3))
        plt.xticks(rotation=45)
        
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
    return fig


def plot_asset_allocation(
    allocations: List[Dict[str, float]],
    dates: Optional[List] = None,
    asset_classes: List[str] = ['stocks', 'bonds', 'commodities', 'cash'],
    title: str = 'Asset Allocation Over Time',
    save_path: Optional[str] = None
):
    """
    Plot stacked area chart of asset allocation.
    
    Args:
        allocations: List of allocation dictionaries
        dates: Optional list of dates
        asset_classes: List of asset class names
        title: Plot title
        save_path: Path to save figure
    """
    fig, ax = plt.subplots(figsize=(12, 6))
    
    if dates is not None:
        x = dates
    else:
        x = np.arange(len(allocations))
        
    # Extract allocations for each asset class
    data = {ac: [] for ac in asset_classes}
    
    for alloc in allocations:
        for ac in asset_classes:
            data[ac].append(alloc.get(ac, 0))
            
    # Convert to arrays
    arrays = [np.array(data[ac]) for ac in asset_classes]
    
    # Colors
    colors = ['#2E86AB', '#A23B72', '#F18F01', '#C73E1D']
    
    ax.stackplot(x, *arrays, labels=asset_classes, colors=colors[:len(asset_classes)])
    
    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.set_xlabel('Date' if dates is not None else 'Trading Day')
    ax.set_ylabel('Allocation (%)')
    ax.legend(loc='upper left')
    ax.set_ylim(0, 1)
    
    if dates is not None:
        ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
        ax.xaxis.set_major_locator(mdates.MonthLocator(interval=3))
        plt.xticks(rotation=45)
        
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
    return fig


def plot_returns_distribution(
    returns: np.ndarray,
    title: str = 'Daily Returns Distribution',
    save_path: Optional[str] = None
):
    """
    Plot histogram of daily returns.
    
    Args:
        returns: Array of daily returns
        title: Plot title
        save_path: Path to save figure
    """
    fig, ax = plt.subplots(figsize=(10, 6))
    
    ax.hist(returns, bins=50, density=True, alpha=0.7, color='#2E86AB', edgecolor='white')
    
    # Add normal distribution overlay
    mu, sigma = np.mean(returns), np.std(returns)
    x = np.linspace(mu - 4*sigma, mu + 4*sigma, 100)
    y = (1/(sigma * np.sqrt(2*np.pi))) * np.exp(-0.5*((x-mu)/sigma)**2)
    ax.plot(x, y, 'r-', linewidth=2, label=f'Normal (μ={mu:.4f}, σ={sigma:.4f})')
    
    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.set_xlabel('Daily Return')
    ax.set_ylabel('Density')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
    return fig


def plot_drawdown(
    values: np.ndarray,
    dates: Optional[List] = None,
    title: str = 'Portfolio Drawdown',
    save_path: Optional[str] = None
):
    """
    Plot drawdown over time.
    
    Args:
        values: Array of portfolio values
        dates: Optional list of dates
        title: Plot title
        save_path: Path to save figure
    """
    fig, ax = plt.subplots(figsize=(12, 4))
    
    if dates is not None:
        x = dates
    else:
        x = np.arange(len(values))
        
    # Compute drawdown
    running_max = np.maximum.accumulate(values)
    drawdown = (running_max - values) / running_max * 100
    
    ax.fill_between(x, 0, -drawdown, color='#C73E1D', alpha=0.7)
    
    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.set_xlabel('Date' if dates is not None else 'Trading Day')
    ax.set_ylabel('Drawdown (%)')
    ax.grid(True, alpha=0.3)
    
    if dates is not None:
        ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
        ax.xaxis.set_major_locator(mdates.MonthLocator(interval=3))
        plt.xticks(rotation=45)
        
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
    return fig


def create_performance_summary(
    metrics: Dict,
    save_path: Optional[str] = None
) -> str:
    """
    Create text summary of performance metrics.
    
    Args:
        metrics: Dictionary of metrics
        save_path: Path to save summary
        
    Returns:
        Formatted summary string
    """
    lines = [
        "=" * 50,
        "PERFORMANCE SUMMARY",
        "=" * 50,
        "",
        f"Final Portfolio Value:  ${metrics.get('final_value', 0):,.2f}",
        f"Total Return:           {metrics.get('return_rate', 0)*100:+.2f}%",
        f"CAGR:                   {metrics.get('cagr', 0)*100:+.2f}%",
        f"Sharpe Ratio:           {metrics.get('sharpe_ratio', 0):.2f}",
        f"Maximum Drawdown:       {metrics.get('max_drawdown', 0)*100:.2f}%",
        f"Calmar Ratio:           {metrics.get('calmar_ratio', 0):.2f}",
        "",
        "=" * 50
    ]
    
    summary = "\n".join(lines)
    
    if save_path:
        with open(save_path, 'w') as f:
            f.write(summary)
            
    return summary

