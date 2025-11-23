"""
Quick Validation Script

This script runs quick validation on a small subset of data
to quickly check model performance.
"""

import sys
import argparse
from pathlib import Path

# Add project root to path
project_root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(project_root))

import torch
from torch.utils.data import DataLoader, Subset

from scripts.train import load_training_config, create_data_loaders, create_models
from src.training import setup_device, set_seed
from src.training.validator import Validator


def quick_validate(
    checkpoint_path: str,
    config_path: str = None,
    num_samples: int = 10
):
    """
    Run quick validation on a checkpoint.
    
    Args:
        checkpoint_path: Path to model checkpoint
        config_path: Path to training config
        num_samples: Number of validation samples to use
    """
    print("="*60)
    print("QUICK VALIDATION")
    print("="*60)
    print(f"Checkpoint: {checkpoint_path}")
    print(f"Number of samples: {num_samples}")
    print("="*60 + "\n")
    
    # Set random seed
    set_seed(42)
    
    # Load configuration
    config = load_training_config(config_path)
    
    # Setup device
    train_config = config.get('training', {})
    device = setup_device(train_config.get('device', 'cuda'))
    
    # Create data loaders
    print("[INFO] Creating data loaders...")
    train_loader, val_loader = create_data_loaders(config)
    
    # Create subset for quick validation
    dataset = val_loader.dataset
    total_samples = len(dataset)
    num_samples = min(num_samples, total_samples)
    
    indices = torch.randperm(total_samples)[:num_samples].tolist()
    subset = Subset(dataset, indices)
    
    quick_val_loader = DataLoader(
        subset,
        batch_size=1,
        shuffle=False,
        num_workers=2,
        pin_memory=True
    )
    
    print(f"[INFO] Created quick validation loader with {num_samples} samples")
    
    # Create models
    print("[INFO] Creating models...")
    generator, discriminator, total_loss = create_models(config)
    
    # Load checkpoint
    print(f"[INFO] Loading checkpoint: {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location=device)
    generator.load_state_dict(checkpoint['generator_state_dict'])
    
    if 'epoch' in checkpoint:
        print(f"[INFO] Checkpoint epoch: {checkpoint['epoch']}")
    if 'best_psnr' in checkpoint:
        print(f"[INFO] Checkpoint best PSNR: {checkpoint['best_psnr']:.4f}")
    
    # Create validator
    val_save_dir = train_config.get('val_save_dir', 'validation_output')
    validator = Validator(
        generator=generator,
        val_loader=quick_val_loader,
        device=device,
        save_dir=val_save_dir,
        save_images=True,
        num_samples=num_samples
    )
    
    # Run validation
    print("\n[INFO] Running validation...")
    metrics = validator.validate(epoch=0)
    
    # Print results
    print("\n" + "="*60)
    print("VALIDATION RESULTS")
    print("="*60)
    print(f"PSNR: {metrics['psnr']:.4f} dB")
    print(f"SSIM: {metrics['ssim']:.4f}")
    print(f"Number of samples: {metrics['num_samples']}")
    print("="*60)


def main():
    """Main function."""
    parser = argparse.ArgumentParser(description='Quick validation on checkpoint')
    parser.add_argument(
        'checkpoint',
        type=str,
        help='Path to model checkpoint'
    )
    parser.add_argument(
        '--config',
        type=str,
        default=None,
        help='Path to training configuration file'
    )
    parser.add_argument(
        '--num_samples',
        type=int,
        default=10,
        help='Number of validation samples (default: 10)'
    )
    
    args = parser.parse_args()
    
    quick_validate(
        checkpoint_path=args.checkpoint,
        config_path=args.config,
        num_samples=args.num_samples
    )


if __name__ == "__main__":
    main()

