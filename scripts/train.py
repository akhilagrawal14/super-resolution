"""
Training Script for Super-Resolution Model

This script trains the super-resolution model using the configured training pipeline.
"""

import sys
import argparse
from pathlib import Path

# Add project root to path
project_root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(project_root))

import torch
from torch.utils.data import DataLoader

from src.training import Trainer, setup_device, set_seed
from src.data import get_train_loader, get_val_loader
from src.models import (
    create_generator_from_config,
    create_discriminator_from_config,
    create_total_loss_from_config
)
from src.utils.config import (
    load_yaml_config,
    get_model_config,
    get_loss_config,
    get_degradation_config,
    get_augmentation_config
)


def load_training_config(config_path: str = None):
    """
    Load training configuration.
    
    Args:
        config_path: Path to training config file
        
    Returns:
        Configuration dictionary
    """
    if config_path is None:
        config_path = project_root / "configs" / "train_config.yaml"
    
    config = load_yaml_config(config_path)
    return config


def create_data_loaders(config):
    """
    Create training and validation data loaders.
    
    Args:
        config: Training configuration
        
    Returns:
        Tuple of (train_loader, val_loader)
    """
    train_config = config.get('training', {})
    
    # Get data paths
    train_hr_dir = train_config.get('train_hr_dir', 'data/train_val_split/train/HR')
    val_hr_dir = train_config.get('val_hr_dir', 'data/train_val_split/val/HR')
    
    # Get data loading parameters
    batch_size = train_config.get('batch_size', 16)
    num_workers = train_config.get('num_workers', 4)
    patch_size = train_config.get('patch_size', 96)
    scale_factor = train_config.get('scale_factor', 2)
    
    # Load degradation and augmentation configs
    degradation_preset = config.get('degradation', {}).get('preset', 'medium')
    augmentation_preset = config.get('augmentation', {}).get('preset', 'medium')
    use_augmentation = config.get('augmentation', {}).get('use_augmentation', True)
    
    degradation_config = get_degradation_config(preset=degradation_preset)
    augmentation_config = get_augmentation_config(preset=augmentation_preset)
    
    # Create training loader
    print(f"[INFO] Creating training loader from {train_hr_dir}")
    train_loader = get_train_loader(
        hr_dir=train_hr_dir,
        batch_size=batch_size,
        num_workers=num_workers,
        patch_size=patch_size,
        scale_factor=scale_factor,
        degradation_config=degradation_config,
        augmentation_config=augmentation_config,
        use_augmentation=use_augmentation
    )
    
    # Create validation loader
    print(f"[INFO] Creating validation loader from {val_hr_dir}")
    val_loader = get_val_loader(
        hr_dir=val_hr_dir,
        batch_size=1,  # Usually 1 for validation to avoid size issues
        num_workers=2,
        scale_factor=scale_factor,
        degradation_config=None,  # Fixed degradation for validation
        use_augmentation=False  # No augmentation for validation
    )
    
    return train_loader, val_loader


def create_models(config):
    """
    Create generator, discriminator, and loss function.
    
    Args:
        config: Training configuration
        
    Returns:
        Tuple of (generator, discriminator, total_loss)
    """
    # Load model config
    model_preset = config.get('model', {}).get('preset', 'medium')
    model_config = get_model_config(preset=model_preset)
    
    # Create generator
    print("[INFO] Creating generator...")
    generator = create_generator_from_config(model_config, init_weights_flag=True)
    print(f"[INFO] Generator created with {sum(p.numel() for p in generator.parameters()):,} parameters")
    
    # Create discriminator
    print("[INFO] Creating discriminator...")
    discriminator = create_discriminator_from_config(model_config, init_weights_flag=True)
    print(f"[INFO] Discriminator created with {sum(p.numel() for p in discriminator.parameters()):,} parameters")
    
    # Load loss config
    loss_preset = config.get('loss', {}).get('preset', 'medium')
    loss_config = get_loss_config(preset=loss_preset)
    
    # Create total loss
    print("[INFO] Creating loss function...")
    total_loss = create_total_loss_from_config(loss_config)
    print("[INFO] Loss function created")
    
    return generator, discriminator, total_loss


def main():
    """Main training function."""
    parser = argparse.ArgumentParser(description='Train super-resolution model')
    parser.add_argument(
        '--config',
        type=str,
        default=None,
        help='Path to training configuration file (default: configs/train_config.yaml)'
    )
    parser.add_argument(
        '--resume',
        type=str,
        default=None,
        help='Path to checkpoint to resume training from'
    )
    parser.add_argument(
        '--seed',
        type=int,
        default=42,
        help='Random seed for reproducibility (default: 42)'
    )
    
    args = parser.parse_args()
    
    # Set random seed
    set_seed(args.seed)
    
    # Load configuration
    print("[INFO] Loading configuration...")
    config = load_training_config(args.config)
    
    # Setup device
    train_config = config.get('training', {})
    device = setup_device(train_config.get('device', 'cuda'))
    
    # Create data loaders
    print("[INFO] Creating data loaders...")
    train_loader, val_loader = create_data_loaders(config)
    
    # Create models
    print("[INFO] Creating models...")
    generator, discriminator, total_loss = create_models(config)
    
    # Create trainer
    print("[INFO] Creating trainer...")
    trainer = Trainer(
        generator=generator,
        discriminator=discriminator,
        total_loss=total_loss,
        train_loader=train_loader,
        val_loader=val_loader,
        config=config,
        device=device
    )
    
    # Start training
    print("[INFO] Starting training...")
    resume_from = args.resume or train_config.get('resume_from')
    trainer.train(resume_from=resume_from)
    
    print("[INFO] Training completed!")


if __name__ == "__main__":
    main()

