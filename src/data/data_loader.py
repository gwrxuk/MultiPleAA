"""
Data Loader Module
Fetches financial data from Yahoo Finance for stocks, bonds, and commodities.
"""

import os
import pandas as pd
import numpy as np
import yfinance as yf
from datetime import datetime
from typing import Dict, List, Optional, Tuple
import logging

logger = logging.getLogger(__name__)


class DataLoader:
    """
    Loads financial data for multiple asset classes.
    
    Asset Classes:
    - Stocks: S&P 100 constituents
    - Bonds: Treasury ETFs and bond ETFs
    - Commodities: Commodity ETFs
    """
    
    # Default securities for each asset class
    DEFAULT_STOCKS = [
        'AAPL', 'NVDA', 'AMZN', 'GOOGL', 'MSFT', 'META', 'TSLA', 'BRK-B', 
        'JPM', 'V', 'UNH', 'MA', 'HD', 'PG', 'JNJ', 'XOM', 'CVX', 'ABBV',
        'MRK', 'LLY', 'PEP', 'KO', 'COST', 'TMO', 'DHR', 'AVGO', 'MCD',
        'WMT', 'CSCO', 'ACN', 'ABT', 'VZ', 'ADBE', 'CRM', 'NKE', 'CMCSA',
        'PFE', 'NFLX', 'INTC', 'AMD', 'TXN', 'QCOM', 'HON', 'IBM', 'AMGN',
        'PM', 'UNP', 'CAT', 'RTX', 'GE', 'BA', 'LOW', 'SPGI', 'GS', 'BLK',
        'MMM', 'AXP', 'SBUX', 'CVS', 'MDLZ', 'GILD', 'ADI', 'ISRG', 'T',
        'LMT', 'DE', 'SYK', 'BKNG', 'MO', 'ZTS', 'PYPL', 'DUK', 'SO'
    ]
    
    DEFAULT_BONDS = [
        'BND', 'AGG', 'LQD', 'HYG', 'TIP', 'MUB', 'VCIT', 'VCSH', 'BSV',
        'BIV', 'IGSB', 'IGIB', 'GOVT', 'SCHO', 'SCHR', 'SPTS', 'SPTI'
    ]
    
    TREASURIES = ['BIL', 'SGOV', 'IEF', 'VGIT', 'SHY', 'TLT']
    
    DEFAULT_COMMODITIES = [
        'GLD', 'SLV', 'USO', 'UNG', 'DBC', 'PDBC', 'IAU', 'PPLT', 'PALL',
        'CPER', 'JJC', 'CORN', 'WEAT', 'SOYB', 'DBA', 'DJP', 'GSG', 'USCI'
    ]
    
    # Market index ETFs for reference
    MARKET_INDICES = ['SPY', 'QQQ', 'IWM', 'DIA']
    
    def __init__(
        self,
        stocks: Optional[List[str]] = None,
        bonds: Optional[List[str]] = None,
        commodities: Optional[List[str]] = None,
        treasuries: Optional[List[str]] = None,
        start_date: str = "2015-01-01",
        end_date: str = "2024-12-31",
        data_dir: str = "./data"
    ):
        """
        Initialize DataLoader.
        
        Args:
            stocks: List of stock tickers
            bonds: List of bond ETF tickers
            commodities: List of commodity ETF tickers
            treasuries: List of treasury ETF tickers
            start_date: Start date for data fetch
            end_date: End date for data fetch
            data_dir: Directory to cache data
        """
        self.stocks = stocks or self.DEFAULT_STOCKS
        self.bonds = bonds or self.DEFAULT_BONDS
        self.commodities = commodities or self.DEFAULT_COMMODITIES
        self.treasuries = treasuries or self.TREASURIES
        self.start_date = start_date
        self.end_date = end_date
        self.data_dir = data_dir
        
        os.makedirs(data_dir, exist_ok=True)
        
        self.data: Dict[str, Dict[str, pd.DataFrame]] = {
            'stocks': {},
            'bonds': {},
            'commodities': {},
            'treasuries': {}
        }
        
    def fetch_data(self, tickers: List[str]) -> Dict[str, pd.DataFrame]:
        """
        Fetch OHLCV data for a list of tickers.
        
        Args:
            tickers: List of ticker symbols
            
        Returns:
            Dictionary mapping ticker to DataFrame with OHLCV data
        """
        data = {}
        failed = []
        
        for ticker in tickers:
            try:
                cache_path = os.path.join(self.data_dir, f"{ticker}.csv")
                
                if os.path.exists(cache_path):
                    df = pd.read_csv(cache_path, index_col=0, parse_dates=True)
                    logger.info(f"Loaded {ticker} from cache")
                else:
                    logger.info(f"Fetching {ticker} from Yahoo Finance")
                    ticker_data = yf.Ticker(ticker)
                    df = ticker_data.history(start=self.start_date, end=self.end_date)
                    
                    if len(df) > 0:
                        df = df[['Open', 'High', 'Low', 'Close', 'Volume']]
                        df.columns = ['open', 'high', 'low', 'close', 'volume']
                        df.to_csv(cache_path)
                
                if len(df) > 0:
                    data[ticker] = df
                else:
                    failed.append(ticker)
                    
            except Exception as e:
                logger.warning(f"Failed to fetch {ticker}: {e}")
                failed.append(ticker)
                
        if failed:
            logger.warning(f"Failed to fetch: {failed}")
            
        return data
    
    def load_all_data(self) -> Dict[str, Dict[str, pd.DataFrame]]:
        """
        Load data for all asset classes.
        
        Returns:
            Nested dictionary: asset_class -> ticker -> DataFrame
        """
        logger.info("Loading stocks data...")
        self.data['stocks'] = self.fetch_data(self.stocks)
        
        logger.info("Loading bonds data...")
        self.data['bonds'] = self.fetch_data(self.bonds)
        
        logger.info("Loading commodities data...")
        self.data['commodities'] = self.fetch_data(self.commodities)
        
        logger.info("Loading treasuries data...")
        self.data['treasuries'] = self.fetch_data(self.treasuries)
        
        # Log summary
        for asset_class, securities in self.data.items():
            logger.info(f"{asset_class}: {len(securities)} securities loaded")
            
        return self.data
    
    def get_aligned_data(
        self,
        asset_class: str,
        feature: str = 'close'
    ) -> pd.DataFrame:
        """
        Get aligned data for an asset class where all securities have the same dates.
        
        Args:
            asset_class: One of 'stocks', 'bonds', 'commodities', 'treasuries'
            feature: Feature to extract ('open', 'high', 'low', 'close', 'volume')
            
        Returns:
            DataFrame with securities as columns and dates as index
        """
        if asset_class not in self.data:
            raise ValueError(f"Unknown asset class: {asset_class}")
            
        securities_data = self.data[asset_class]
        if not securities_data:
            raise ValueError(f"No data for {asset_class}")
            
        # Extract feature and align
        feature_data = {}
        for ticker, df in securities_data.items():
            if feature in df.columns:
                feature_data[ticker] = df[feature]
                
        aligned_df = pd.DataFrame(feature_data)
        aligned_df = aligned_df.dropna()
        
        return aligned_df
    
    def get_all_features(
        self,
        asset_class: str
    ) -> Dict[str, pd.DataFrame]:
        """
        Get all OHLCV features for an asset class.
        
        Args:
            asset_class: One of 'stocks', 'bonds', 'commodities', 'treasuries'
            
        Returns:
            Dictionary mapping feature name to aligned DataFrame
        """
        features = {}
        for feature in ['open', 'high', 'low', 'close', 'volume']:
            try:
                features[feature] = self.get_aligned_data(asset_class, feature)
            except Exception as e:
                logger.warning(f"Could not get {feature} for {asset_class}: {e}")
                
        return features
    
    def get_common_dates(self) -> pd.DatetimeIndex:
        """
        Get dates common to all asset classes.
        
        Returns:
            DatetimeIndex of common dates
        """
        all_dates = []
        
        for asset_class in self.data:
            try:
                close_df = self.get_aligned_data(asset_class, 'close')
                all_dates.append(set(close_df.index))
            except:
                continue
                
        if not all_dates:
            raise ValueError("No data available")
            
        common_dates = set.intersection(*all_dates)
        return pd.DatetimeIndex(sorted(common_dates))
    
    def split_train_test(
        self,
        train_ratio: float = 0.8
    ) -> Tuple[pd.DatetimeIndex, pd.DatetimeIndex]:
        """
        Split dates into train and test sets.
        
        Args:
            train_ratio: Ratio of training data
            
        Returns:
            Tuple of (train_dates, test_dates)
        """
        dates = self.get_common_dates()
        split_idx = int(len(dates) * train_ratio)
        
        train_dates = dates[:split_idx]
        test_dates = dates[split_idx:]
        
        return train_dates, test_dates
    
    def get_walk_forward_splits(
        self,
        num_phases: int = 8,
        train_days: int = 502,
        test_days: int = 124
    ) -> List[Tuple[pd.DatetimeIndex, pd.DatetimeIndex]]:
        """
        Create walk-forward testing splits.
        
        Args:
            num_phases: Number of phases
            train_days: Training days per phase
            test_days: Testing days per phase
            
        Returns:
            List of (train_dates, test_dates) tuples
        """
        dates = self.get_common_dates()
        splits = []
        
        phase_length = train_days + test_days
        
        for i in range(num_phases):
            start_idx = i * test_days
            
            if start_idx + phase_length > len(dates):
                break
                
            train_start = start_idx
            train_end = start_idx + train_days
            test_start = train_end
            test_end = min(test_start + test_days, len(dates))
            
            train_dates = dates[train_start:train_end]
            test_dates = dates[test_start:test_end]
            
            splits.append((train_dates, test_dates))
            
        return splits

