"""
Trial Training Script

This script runs a quick trial training on a small subset of data
to test the training pipeline and debug any issues.
"""

import sys
import argparse
from pathlib import Path

# Add project root to path
project_root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(project_root))

import torch
from torch.utils.data import DataLoader, Subset

from scripts.train import (
    load_training_config,
    create_data_loaders,
    create_models
)
from src.training import Trainer, setup_device, set_seed
from src.training.debug import (
    validate_data_loader,
    check_model_outputs,
    print_training_summary
)


def create_trial_config(base_config, num_samples=100, num_epochs=5):
    """
    Create a trial configuration from base config.
    
    Args:
        base_config: Base training configuration
        num_samples: Number of training samples to use
        num_epochs: Number of epochs for trial
        
    Returns:
        Modified configuration for trial
    """
    trial_config = base_config.copy()
    
    # Modify training parameters
    trial_config['training']['num_epochs'] = num_epochs
    trial_config['training']['save_interval'] = 1  # Save every epoch
    trial_config['training']['val_interval'] = 1   # Validate every epoch
    trial_config['training']['log_interval'] = 10  # Log more frequently
    
    # Reduce batch size if needed
    if trial_config['training']['batch_size'] > 8:
        trial_config['training']['batch_size'] = 8
    
    # Disable W&B for quick trials (optional)
    # trial_config['training']['wandb']['enabled'] = False
    
    return trial_config


def create_trial_data_loader(full_loader, num_samples=100):
    """
    Create a subset data loader for trial training.
    
    Args:
        full_loader: Full training data loader
        num_samples: Number of samples to use
        
    Returns:
        Subset data loader
    """
    dataset = full_loader.dataset
    total_samples = len(dataset)
    num_samples = min(num_samples, total_samples)
    
    # Create random subset
    indices = torch.randperm(total_samples)[:num_samples].tolist()
    subset = Subset(dataset, indices)
    
    # Create new loader with subset
    trial_loader = DataLoader(
        subset,
        batch_size=full_loader.batch_size,
        shuffle=True,
        num_workers=full_loader.num_workers,
        pin_memory=full_loader.pin_memory
    )
    
    print(f"[INFO] Created trial loader with {num_samples} samples (from {total_samples} total)")
    
    return trial_loader


def run_trial_training(
    config_path=None,
    num_samples=100,
    num_epochs=5,
    seed=42,
    debug=True
):
    """
    Run trial training on a small subset.
    
    Args:
        config_path: Path to training config
        num_samples: Number of training samples
        num_epochs: Number of epochs
        seed: Random seed
        debug: Whether to run debugging checks
    """
    print("="*60)
    print("TRIAL TRAINING")
    print("="*60)
    print(f"Number of samples: {num_samples}")
    print(f"Number of epochs: {num_epochs}")
    print("="*60 + "\n")
    
    # Set random seed
    set_seed(seed)
    
    # Load configuration
    print("[INFO] Loading configuration...")
    base_config = load_training_config(config_path)
    trial_config = create_trial_config(base_config, num_samples, num_epochs)
    
    # Setup device
    train_config = trial_config.get('training', {})
    device = setup_device(train_config.get('device', 'cuda'))
    
    # Create data loaders
    print("[INFO] Creating data loaders...")
    train_loader, val_loader = create_data_loaders(trial_config)
    
    # Create trial subset loader
    trial_train_loader = create_trial_data_loader(train_loader, num_samples)
    
    # Debug: Validate data loader
    if debug:
        print("\n[DEBUG] Validating data loader...")
        validate_data_loader(trial_train_loader, num_batches=3)
    
    # Create models
    print("\n[INFO] Creating models...")
    generator, discriminator, total_loss = create_models(trial_config)
    
    # Debug: Check model outputs
    if debug:
        print("\n[DEBUG] Checking model outputs...")
        sample_lr = torch.randn(1, 3, 64, 64).to(device)
        check_model_outputs(generator, sample_lr)
        sample_hr = torch.randn(1, 3, 128, 128).to(device)
        check_model_outputs(discriminator, sample_hr)
    
    # Create trainer
    print("\n[INFO] Creating trainer...")
    trainer = Trainer(
        generator=generator,
        discriminator=discriminator,
        total_loss=total_loss,
        train_loader=trial_train_loader,
        val_loader=val_loader,
        config=trial_config,
        device=device
    )
    
    # Start training
    print("\n[INFO] Starting trial training...")
    print("="*60 + "\n")
    
    trainer.train()
    
    print("\n" + "="*60)
    print("TRIAL TRAINING COMPLETED")
    print("="*60)
    print(f"Best PSNR: {trainer.best_psnr:.4f}")
    print("="*60)


def main():
    """Main function."""
    parser = argparse.ArgumentParser(description='Run trial training on small subset')
    parser.add_argument(
        '--config',
        type=str,
        default=None,
        help='Path to training configuration file'
    )
    parser.add_argument(
        '--num_samples',
        type=int,
        default=100,
        help='Number of training samples to use (default: 100)'
    )
    parser.add_argument(
        '--num_epochs',
        type=int,
        default=5,
        help='Number of epochs for trial (default: 5)'
    )
    parser.add_argument(
        '--seed',
        type=int,
        default=42,
        help='Random seed (default: 42)'
    )
    parser.add_argument(
        '--no-debug',
        action='store_true',
        help='Disable debugging checks'
    )
    
    args = parser.parse_args()
    
    run_trial_training(
        config_path=args.config,
        num_samples=args.num_samples,
        num_epochs=args.num_epochs,
        seed=args.seed,
        debug=not args.no_debug
    )


if __name__ == "__main__":
    main()

