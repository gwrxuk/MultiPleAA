#!/usr/bin/env python3
"""
MAMA: Multi-Asset Multi-Agent RL for Portfolio Management

Main entry point for training and testing.

Usage:
    python main.py --mode train
    python main.py --mode test --checkpoint ./models
    python main.py --mode walk_forward
"""

import argparse
import logging
import yaml
import torch
import numpy as np
import random
from pathlib import Path
from datetime import datetime

from src.mama_framework import MAMAFramework

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler('mama_training.log')
    ]
)
logger = logging.getLogger(__name__)


def set_seed(seed: int = 42):
    """Set random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_config(config_path: str = './config/config.yaml') -> dict:
    """Load configuration from YAML file."""
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config


def main():
    parser = argparse.ArgumentParser(
        description='MAMA: Multi-Asset Multi-Agent RL for Portfolio Management'
    )
    parser.add_argument(
        '--mode',
        type=str,
        default='train',
        choices=['train', 'test', 'walk_forward'],
        help='Operation mode'
    )
    parser.add_argument(
        '--config',
        type=str,
        default='./config/config.yaml',
        help='Path to configuration file'
    )
    parser.add_argument(
        '--checkpoint',
        type=str,
        default=None,
        help='Path to model checkpoint for testing'
    )
    parser.add_argument(
        '--device',
        type=str,
        default='cuda' if torch.cuda.is_available() else 'cpu',
        help='Device to use (cuda/cpu)'
    )
    parser.add_argument(
        '--seed',
        type=int,
        default=42,
        help='Random seed'
    )
    parser.add_argument(
        '--epochs',
        type=int,
        default=100,
        help='Number of training epochs'
    )
    parser.add_argument(
        '--phases',
        type=int,
        default=8,
        help='Number of walk-forward phases'
    )
    
    args = parser.parse_args()
    
    # Set seed
    set_seed(args.seed)
    
    # Load configuration
    logger.info(f"Loading configuration from {args.config}")
    config = load_config(args.config)
    
    # Update config with command line args
    config['general']['seed'] = args.seed
    config['general']['device'] = args.device
    
    # Print banner
    print_banner()
    
    # Initialize framework
    logger.info("Initializing MAMA Framework...")
    framework = MAMAFramework(config, device=args.device)
    
    # Setup data
    logger.info("Setting up data...")
    framework.setup_data()
    
    # Setup models
    logger.info("Setting up models...")
    framework.setup_models()
    
    if args.mode == 'train':
        run_training(framework, args)
    elif args.mode == 'test':
        run_testing(framework, args)
    elif args.mode == 'walk_forward':
        run_walk_forward(framework, args)
        
    logger.info("Done!")


def run_training(framework: MAMAFramework, args):
    """Run training mode."""
    logger.info("Starting training...")
    
    # Get train/test split
    train_dates, test_dates = framework.data_loader.split_train_test()
    
    logger.info(f"Training period: {train_dates[0]} to {train_dates[-1]}")
    logger.info(f"Testing period: {test_dates[0]} to {test_dates[-1]}")
    
    # Pretrain GNN-SRLs
    framework.pretrain_gnn_srls(train_dates, epochs=50)
    
    # TODO: Full training loop
    # This would involve creating the trading environment and running epochs
    
    # Save models
    save_dir = Path(framework.config['general']['save_dir'])
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    save_path = save_dir / f'mama_{timestamp}'
    
    framework.save(str(save_path))
    logger.info(f"Training complete. Models saved to {save_path}")


def run_testing(framework: MAMAFramework, args):
    """Run testing mode."""
    if args.checkpoint is None:
        logger.error("Checkpoint path required for testing mode")
        return
        
    logger.info(f"Loading checkpoint from {args.checkpoint}")
    framework.load(args.checkpoint)
    
    # Get test dates
    _, test_dates = framework.data_loader.split_train_test()
    
    logger.info(f"Testing period: {test_dates[0]} to {test_dates[-1]}")
    
    # TODO: Create testing environment and run test
    
    logger.info("Testing complete")


def run_walk_forward(framework: MAMAFramework, args):
    """Run walk-forward testing."""
    logger.info(f"Starting walk-forward testing with {args.phases} phases...")
    
    results = framework.run_walk_forward(
        num_phases=args.phases,
        train_epochs=args.epochs
    )
    
    # Print summary
    logger.info("\n" + "="*60)
    logger.info("WALK-FORWARD TESTING RESULTS")
    logger.info("="*60)
    
    for result in results:
        logger.info(f"\nPhase {result['phase']}:")
        logger.info(f"  Train: {result['train_dates']}")
        logger.info(f"  Test: {result['test_dates']}")
        
    # Save results
    results_dir = Path(framework.config['general']['results_dir'])
    results_dir.mkdir(parents=True, exist_ok=True)
    
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    results_path = results_dir / f'walk_forward_{timestamp}.yaml'
    
    with open(results_path, 'w') as f:
        yaml.dump(results, f)
        
    logger.info(f"\nResults saved to {results_path}")


def print_banner():
    """Print MAMA banner."""
    banner = """
    ╔══════════════════════════════════════════════════════════════╗
    ║                                                              ║
    ║     ███╗   ███╗ █████╗ ███╗   ███╗ █████╗                   ║
    ║     ████╗ ████║██╔══██╗████╗ ████║██╔══██╗                  ║
    ║     ██╔████╔██║███████║██╔████╔██║███████║                  ║
    ║     ██║╚██╔╝██║██╔══██║██║╚██╔╝██║██╔══██║                  ║
    ║     ██║ ╚═╝ ██║██║  ██║██║ ╚═╝ ██║██║  ██║                  ║
    ║     ╚═╝     ╚═╝╚═╝  ╚═╝╚═╝     ╚═╝╚═╝  ╚═╝                  ║
    ║                                                              ║
    ║     Multi-Asset Multi-Agent Reinforcement Learning           ║
    ║     for Portfolio Management                                 ║
    ║                                                              ║
    ║     Inspired by Kim & Lee (2025)                            ║
    ║     IEEE ACCESS, Vol. 13, pp. 194456-194474                 ║
    ║                                                              ║
    ║     ⚠️  Unofficial Implementation - For Educational Use      ║
    ║                                                              ║
    ╚══════════════════════════════════════════════════════════════╝
    """
    print(banner)


if __name__ == '__main__':
    main()

