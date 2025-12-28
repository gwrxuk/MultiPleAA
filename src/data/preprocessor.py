"""
Data Preprocessor Module
Normalizes and prepares data for the MAMA framework.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional
from sklearn.preprocessing import RobustScaler
import torch
from torch.utils.data import Dataset
import logging

logger = logging.getLogger(__name__)


class DataPreprocessor:
    """
    Preprocesses financial data using robust standardization.
    
    Features normalized:
    - Opening price
    - Highest price
    - Lowest price
    - Closing price
    - Volume
    """
    
    def __init__(
        self,
        window_size: int = 20,
        use_robust_scale: bool = True
    ):
        """
        Initialize preprocessor.
        
        Args:
            window_size: Sliding window size (Nw in paper)
            use_robust_scale: Whether to use robust standardization
        """
        self.window_size = window_size
        self.use_robust_scale = use_robust_scale
        self.scalers: Dict[str, Dict[str, RobustScaler]] = {}
        
    def normalize_features(
        self,
        data: pd.DataFrame,
        asset_class: str,
        ticker: str,
        fit: bool = True
    ) -> np.ndarray:
        """
        Normalize OHLCV features using robust standardization.
        
        Args:
            data: DataFrame with OHLCV data
            asset_class: Asset class name
            ticker: Security ticker
            fit: Whether to fit the scaler
            
        Returns:
            Normalized features array of shape (num_days, 5)
        """
        features = data[['open', 'high', 'low', 'close', 'volume']].values
        
        if self.use_robust_scale:
            if asset_class not in self.scalers:
                self.scalers[asset_class] = {}
                
            if fit or ticker not in self.scalers[asset_class]:
                scaler = RobustScaler()
                normalized = scaler.fit_transform(features)
                self.scalers[asset_class][ticker] = scaler
            else:
                scaler = self.scalers[asset_class][ticker]
                normalized = scaler.transform(features)
        else:
            normalized = features
            
        return normalized.astype(np.float32)
    
    def create_sliding_windows(
        self,
        features: np.ndarray
    ) -> np.ndarray:
        """
        Create sliding window sequences.
        
        Args:
            features: Normalized features of shape (num_days, num_features)
            
        Returns:
            Windows of shape (num_windows, window_size, num_features)
        """
        num_days, num_features = features.shape
        num_windows = num_days - self.window_size + 1
        
        windows = np.zeros((num_windows, self.window_size, num_features), dtype=np.float32)
        
        for i in range(num_windows):
            windows[i] = features[i:i + self.window_size]
            
        return windows
    
    def prepare_asset_class_data(
        self,
        data: Dict[str, pd.DataFrame],
        asset_class: str,
        dates: Optional[pd.DatetimeIndex] = None,
        fit: bool = True
    ) -> Tuple[np.ndarray, List[str]]:
        """
        Prepare data for an entire asset class.
        
        Args:
            data: Dictionary mapping ticker to DataFrame
            asset_class: Asset class name
            dates: Dates to include (None for all)
            fit: Whether to fit scalers
            
        Returns:
            Tuple of (features array, list of tickers)
            Features shape: (num_securities, num_windows, window_size, num_features)
        """
        all_features = []
        valid_tickers = []
        
        for ticker, df in data.items():
            try:
                if dates is not None:
                    df = df.loc[df.index.intersection(dates)]
                
                if len(df) <= self.window_size:
                    continue
                    
                # Normalize
                normalized = self.normalize_features(df, asset_class, ticker, fit)
                
                # Create windows
                windows = self.create_sliding_windows(normalized)
                
                all_features.append(windows)
                valid_tickers.append(ticker)
                
            except Exception as e:
                logger.warning(f"Failed to process {ticker}: {e}")
                
        if not all_features:
            raise ValueError(f"No valid data for {asset_class}")
            
        # Align windows (take minimum length)
        min_windows = min(f.shape[0] for f in all_features)
        aligned_features = np.stack([f[:min_windows] for f in all_features])
        
        return aligned_features, valid_tickers
    
    def compute_returns(
        self,
        close_prices: pd.DataFrame
    ) -> pd.DataFrame:
        """
        Compute daily returns.
        
        Args:
            close_prices: DataFrame of closing prices
            
        Returns:
            DataFrame of returns
        """
        return close_prices.pct_change().fillna(0)
    
    def compute_forward_returns(
        self,
        close_prices: pd.DataFrame,
        horizon: int = 1
    ) -> pd.DataFrame:
        """
        Compute forward returns (for labels).
        
        Args:
            close_prices: DataFrame of closing prices
            horizon: Forward looking period
            
        Returns:
            DataFrame of forward returns
        """
        return close_prices.shift(-horizon) / close_prices - 1


class MAMADataset(Dataset):
    """
    PyTorch Dataset for MAMA framework.
    """
    
    def __init__(
        self,
        features: np.ndarray,
        returns: np.ndarray,
        tickers: List[str]
    ):
        """
        Initialize dataset.
        
        Args:
            features: Shape (num_securities, num_windows, window_size, num_features)
            returns: Shape (num_securities, num_windows)
            tickers: List of ticker symbols
        """
        self.features = torch.FloatTensor(features)
        self.returns = torch.FloatTensor(returns)
        self.tickers = tickers
        self.num_securities = features.shape[0]
        self.num_windows = features.shape[1]
        
    def __len__(self) -> int:
        return self.num_windows
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Get item at index.
        
        Args:
            idx: Time index
            
        Returns:
            Tuple of (features, returns) for all securities at time idx
        """
        return self.features[:, idx], self.returns[:, idx]


class MultiAssetDataset:
    """
    Dataset combining multiple asset classes for MAMA.
    """
    
    def __init__(
        self,
        preprocessor: DataPreprocessor,
        data_loader,
        dates: Optional[pd.DatetimeIndex] = None,
        fit: bool = True
    ):
        """
        Initialize multi-asset dataset.
        
        Args:
            preprocessor: DataPreprocessor instance
            data_loader: DataLoader instance with loaded data
            dates: Dates to include
            fit: Whether to fit scalers
        """
        self.preprocessor = preprocessor
        self.data = {}
        self.tickers = {}
        
        # Process each asset class
        for asset_class in ['stocks', 'bonds', 'commodities']:
            if data_loader.data[asset_class]:
                features, tickers = preprocessor.prepare_asset_class_data(
                    data_loader.data[asset_class],
                    asset_class,
                    dates,
                    fit
                )
                self.data[asset_class] = features
                self.tickers[asset_class] = tickers
                
        # Process treasuries separately for RNN-based SRL
        if data_loader.data['treasuries']:
            features, tickers = preprocessor.prepare_asset_class_data(
                data_loader.data['treasuries'],
                'treasuries',
                dates,
                fit
            )
            self.data['treasuries'] = features
            self.tickers['treasuries'] = tickers
            
    def get_batch(self, t: int) -> Dict[str, torch.Tensor]:
        """
        Get batch for time step t.
        
        Args:
            t: Time step
            
        Returns:
            Dictionary mapping asset class to feature tensors
        """
        batch = {}
        for asset_class, features in self.data.items():
            if t < features.shape[1]:
                batch[asset_class] = torch.FloatTensor(features[:, t])
        return batch
    
    @property
    def num_steps(self) -> int:
        """Get number of time steps."""
        return min(f.shape[1] for f in self.data.values())

