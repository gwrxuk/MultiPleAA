"""
Unit tests for MAMA models.
"""

import pytest
import torch
import numpy as np


class TestGNNSRL:
    """Tests for GNN-based State Representation Learning."""
    
    def test_gnn_srl_init(self):
        """Test GNN-SRL initialization."""
        from src.models.gnn_srl import GNNBasedSRL
        
        model = GNNBasedSRL(
            input_dim=5,
            hidden_dim=64,
            output_dim=32
        )
        
        assert model is not None
        
    def test_gnn_srl_forward(self):
        """Test GNN-SRL forward pass."""
        from src.models.gnn_srl import GNNBasedSRL
        
        model = GNNBasedSRL(
            input_dim=5,
            hidden_dim=64,
            output_dim=32
        )
        
        # Create dummy input: (num_securities, window_size, input_dim)
        x = torch.randn(10, 20, 5)
        
        output = model(x)
        
        assert 'state' in output
        assert 'sg_rankings' in output
        assert 'hg_rankings' in output
        assert output['state'].shape[0] == 10


class TestRNNSRL:
    """Tests for RNN-based State Representation Learning."""
    
    def test_rnn_srl_init(self):
        """Test RNN-SRL initialization."""
        from src.models.rnn_srl import RNNBasedSRL
        
        model = RNNBasedSRL(
            input_dim=5,
            hidden_dim=64,
            output_dim=32,
            num_securities=6
        )
        
        assert model is not None
        
    def test_rnn_srl_forward(self):
        """Test RNN-SRL forward pass."""
        from src.models.rnn_srl import RNNBasedSRL
        
        model = RNNBasedSRL(
            input_dim=5,
            hidden_dim=64,
            output_dim=32,
            num_securities=6
        )
        
        # Create dummy input: (num_securities, window_size, input_dim)
        x = torch.randn(6, 20, 5)
        
        output = model(x)
        
        assert output.shape[-1] == 32


class TestTD3:
    """Tests for TD3 agent."""
    
    def test_td3_init(self):
        """Test TD3 initialization."""
        from src.models.td3 import TD3Agent
        
        agent = TD3Agent(
            state_dim=32,
            action_dim=4,
            device='cpu'
        )
        
        assert agent is not None
        
    def test_td3_select_action(self):
        """Test TD3 action selection."""
        from src.models.td3 import TD3Agent
        
        agent = TD3Agent(
            state_dim=32,
            action_dim=4,
            device='cpu'
        )
        
        state = np.random.randn(32)
        action = agent.select_action(state)
        
        assert action.shape == (4,)
        assert np.isclose(action.sum(), 1.0, atol=0.1)


class TestMetrics:
    """Tests for evaluation metrics."""
    
    def test_compute_cagr(self):
        """Test CAGR computation."""
        from src.utils.metrics import compute_cagr
        
        cagr = compute_cagr(
            final_value=12000,
            initial_value=10000,
            num_days=252
        )
        
        # Should be approximately 20% for 1 year
        assert 0.15 < cagr < 0.25
        
    def test_compute_sharpe(self):
        """Test Sharpe ratio computation."""
        from src.utils.metrics import compute_sharpe
        
        # Generate returns with mean 0.001 and std 0.01
        returns = np.random.randn(252) * 0.01 + 0.001
        
        sharpe = compute_sharpe(returns)
        
        assert isinstance(sharpe, float)
        
    def test_compute_mdd(self):
        """Test MDD computation."""
        from src.utils.metrics import compute_mdd
        
        # Portfolio with 20% drawdown
        values = np.array([100, 110, 105, 88, 95, 100])
        
        mdd = compute_mdd(values)
        
        # MDD should be 20% (from 110 to 88)
        assert 0.15 < mdd < 0.25


if __name__ == '__main__':
    pytest.main([__file__, '-v'])

