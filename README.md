# MAMA: Multi-Asset Multi-Agent Reinforcement Learning for Portfolio Management

A comprehensive AI-based portfolio management framework that integrates security selection, security allocation, and asset allocation using reinforcement learning.

## 💡 Inspiration

This project is an **independent implementation** inspired by the research paper:

> **"Multi-Asset Multi-Agent Reinforcement Learning for Portfolio Management"**
> Sang-Ho Kim and Ki-Hoon Lee
> IEEE ACCESS, Vol. 13, pp. 194456-194474 (2025)
> DOI: 10.1109/ACCESS.2025.3632201

⚠️ **Disclaimer**: This is NOT the official implementation by the paper's authors. This project was created as a personal learning exercise and open-source contribution, inspired by the concepts and methodology described in the paper. The implementation may differ from the original work.

## 🎯 Key Features

- **Multi-Asset Class Support**: Handles stocks, bonds, commodities, and cash
- **Security Selection**: GNN-based ranking for selecting profitable securities
- **Security Allocation**: Intra-asset RL for determining investment ratios within asset classes
- **Asset Allocation**: Inter-asset RL for portfolio-level asset class allocation
- **Concept Drift Adaptation**: Both non-continual and continual learning for market regime changes
- **Interest Rate Consideration**: RNN-based modeling of treasury yield curves

## 📊 Architecture

```
                    ┌─────────────────────────────────────────┐
                    │          MAMA Framework                  │
                    └─────────────────────────────────────────┘
                                     │
           ┌─────────────────────────┼─────────────────────────┐
           │                         │                         │
           ▼                         ▼                         ▼
    ┌─────────────┐          ┌─────────────┐          ┌─────────────┐
    │   Stocks    │          │   Bonds     │          │ Commodities │
    │  GNN-SRL    │          │  GNN-SRL    │          │  GNN-SRL    │
    └─────────────┘          └─────────────┘          └─────────────┘
           │                         │                         │
           ▼                         ▼                         ▼
    ┌─────────────┐          ┌─────────────┐          ┌─────────────┐
    │ Intra-Asset │          │ Intra-Asset │          │ Intra-Asset │
    │     RL      │          │     RL      │          │     RL      │
    └─────────────┘          └─────────────┘          └─────────────┘
           │                         │                         │
           └─────────────────────────┼─────────────────────────┘
                                     │
                                     ▼
                          ┌─────────────────┐
                          │  RNN-SRL        │◄── Treasuries
                          │  (Interest Rate)│
                          └─────────────────┘
                                     │
                                     ▼
                    ┌───────────────────────────────┐
                    │      Inter-Asset RL           │
                    │  (NC Agent + C Agent)         │
                    └───────────────────────────────┘
                                     │
                                     ▼
                    ┌───────────────────────────────┐
                    │   Portfolio Construction      │
                    │      & Execution              │
                    └───────────────────────────────┘
```

## 🚀 Quick Start

### Using Docker (Recommended)

```bash
# Build and run with GPU support
docker-compose up mama

# Run with CPU only
docker-compose up mama-cpu

# Start TensorBoard for monitoring
docker-compose up tensorboard

# Start Jupyter notebook
docker-compose up jupyter
```

### Local Installation

```bash
# Create virtual environment
python -m venv venv
source venv/bin/activate  # or `venv\Scripts\activate` on Windows

# Install dependencies
pip install -r requirements.txt

# Run training
python main.py --mode train

# Run walk-forward testing
python main.py --mode walk_forward --phases 8

# Test with a checkpoint
python main.py --mode test --checkpoint ./models/mama_20240101_120000
```

## 📁 Project Structure

```
MultiPleAA/
├── config/
│   └── config.yaml           # Configuration file
├── src/
│   ├── data/
│   │   ├── data_loader.py    # Financial data fetching
│   │   └── preprocessor.py   # Data preprocessing
│   ├── models/
│   │   ├── gnn_srl.py        # GNN-based State Representation Learning
│   │   ├── rnn_srl.py        # RNN-based State Representation Learning
│   │   ├── td3.py            # TD3 base implementation
│   │   ├── intra_asset_rl.py # Intra-asset RL for security allocation
│   │   └── inter_asset_rl.py # Inter-asset RL for asset allocation
│   ├── portfolio/
│   │   ├── portfolio_manager.py  # Portfolio construction
│   │   └── trading_env.py        # Trading environment
│   ├── utils/
│   │   ├── metrics.py        # Evaluation metrics
│   │   └── visualization.py  # Plotting functions
│   └── mama_framework.py     # Main framework integration
├── main.py                   # Entry point
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
└── README.md
```

## ⚙️ Configuration

Edit `config/config.yaml` to customize:

```yaml
# Data settings
data:
  stocks:
    securities: ["AAPL", "NVDA", "AMZN", ...]
  bonds:
    treasuries: ["BIL", "SGOV", "IEF", "VGIT", "SHY", "TLT"]
  start_date: "2015-01-01"
  end_date: "2024-12-31"

# Model settings
gnn_srl:
  hidden_dim: 64
  output_dim: 32

# RL settings
intra_asset_rl:
  gamma: 0.99
  tau: 0.005
  exploration_noise: 0.1

# Portfolio settings
portfolio:
  initial_balance: 10000
  transaction_cost: 0.001
```

## 📈 Evaluation Metrics

- **Return Rate**: Total portfolio return
- **CAGR**: Compounded Annual Growth Rate
- **Sharpe Ratio**: Risk-adjusted return
- **Maximum Drawdown (MDD)**: Largest peak-to-trough decline
- **Calmar Ratio**: CAGR / MDD

## 🔬 Key Algorithms

### 1. GNN-based SRL (Security Selection)
- Graph Attention Network (GAT) for simple graphs
- Hypergraph Convolution for capturing higher-order relationships
- Combines non-continual and continual learning

### 2. TD3 with Dynamic Delay
- Twin Delayed DDPG for stable policy learning
- Dynamic delay technique: `d = (epoch mod α) + β`
- Target policy smoothing and clipped double Q-learning

### 3. EWC for Continual Learning
- Elastic Weight Consolidation prevents catastrophic forgetting
- Fisher information matrix estimates parameter importance
- Regularization: `L_ewc = (λ/2) Σ F_i (θ_i - θ*_i)²`

## 📊 Reference Results (From Original Paper)

The following results were **reported in the original paper** (Table 4-6) and serve as a benchmark for this implementation:

| Metric | MAMA | DASS+L | MASA-DC | All-Weather |
|--------|------|--------|---------|-------------|
| Avg Return | **19.1%** | 8.7% | 4.2% | 2.8% |
| Sharpe Ratio | **1.71** | 0.95 | 0.52 | 0.31 |
| Max Drawdown | **11%** | 18% | 24% | 15% |
| CAGR | **40.9%** | 17.9% | 9.5% | 6.2% |

⚠️ **Note**: Results from this implementation may differ from the original paper due to differences in implementation details, hyperparameters, and data sources.

## 🙏 Acknowledgements

This project was inspired by the excellent research work of:
- **Sang-Ho Kim** and **Ki-Hoon Lee** from Kwangwoon University, Seoul, Republic of Korea

Their original research was funded by:
- National Research Foundation of Korea (NRF) under Grant NRF-2022R1F1A1062787
- Research Grant of Kwangwoon University, 2023

I am grateful to the authors for publishing their research, which provided the foundation for this implementation.

## ⚠️ Disclaimer

This is an **unofficial, independent implementation** created for educational and research purposes. It is not affiliated with, endorsed by, or connected to the original paper authors or Kwangwoon University. Results may vary from those reported in the original paper.

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 📚 Original Paper Citation

If you use concepts from this project, please cite the original paper:

```bibtex
@article{kim2025mama,
  title={Multi-Asset Multi-Agent Reinforcement Learning for Portfolio Management},
  author={Kim, Sang-Ho and Lee, Ki-Hoon},
  journal={IEEE Access},
  volume={13},
  pages={194456--194474},
  year={2025},
  doi={10.1109/ACCESS.2025.3632201}
}
```

