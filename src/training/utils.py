"""
Training Utilities

This module provides utility functions for training setup,
including device setup, optimizer creation, and scheduler creation.
"""

import torch
import torch.nn as nn
import torch.optim as optim
from typing import Dict, Optional, Union
import random
import numpy as np


def setup_device(device: str = 'cuda') -> torch.device:
    """
    Setup and return the device for training.
    
    Args:
        device: Device string ('cuda' or 'cpu')
        
    Returns:
        PyTorch device
    """
    if device == 'cuda' and torch.cuda.is_available():
        device = torch.device('cuda')
        print(f"[INFO] Using CUDA device: {torch.cuda.get_device_name(0)}")
    else:
        device = torch.device('cpu')
        print("[INFO] Using CPU device")
    
    return device


def set_seed(seed: int = 42):
    """
    Set random seed for reproducibility.
    
    Args:
        seed: Random seed value
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def create_optimizer(
    model: nn.Module,
    config: Dict,
    name: str = 'optimizer'
) -> optim.Optimizer:
    """
    Create optimizer from configuration.
    
    Args:
        model: PyTorch model
        config: Optimizer configuration dictionary
        name: Name for logging
        
    Returns:
        Optimizer instance
    """
    lr = config.get('lr', 0.0001)
    betas = tuple(config.get('betas', [0.9, 0.999]))
    weight_decay = config.get('weight_decay', 0.0001)
    
    optimizer = optim.Adam(
        model.parameters(),
        lr=lr,
        betas=betas,
        weight_decay=weight_decay
    )
    
    print(f"[INFO] Created {name} with lr={lr}, betas={betas}, weight_decay={weight_decay}")
    
    return optimizer


def create_scheduler(
    optimizer: optim.Optimizer,
    config: Dict,
    num_epochs: int
) -> Optional[optim.lr_scheduler._LRScheduler]:
    """
    Create learning rate scheduler from configuration.
    
    Args:
        optimizer: Optimizer instance
        config: Scheduler configuration dictionary
        num_epochs: Total number of epochs
        
    Returns:
        Scheduler instance or None
    """
    scheduler_type = config.get('type', 'step')
    
    if scheduler_type == 'none' or scheduler_type is None:
        return None
    
    elif scheduler_type == 'step':
        step_size = config.get('step_size', 30)
        gamma = config.get('gamma', 0.5)
        scheduler = optim.lr_scheduler.StepLR(
            optimizer,
            step_size=step_size,
            gamma=gamma
        )
        print(f"[INFO] Created StepLR scheduler: step_size={step_size}, gamma={gamma}")
    
    elif scheduler_type == 'multistep':
        milestones = config.get('milestones', [30, 60, 90])
        gamma = config.get('gamma', 0.5)
        scheduler = optim.lr_scheduler.MultiStepLR(
            optimizer,
            milestones=milestones,
            gamma=gamma
        )
        print(f"[INFO] Created MultiStepLR scheduler: milestones={milestones}, gamma={gamma}")
    
    elif scheduler_type == 'cosine':
        T_max = config.get('T_max', num_epochs)
        scheduler = optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=T_max
        )
        print(f"[INFO] Created CosineAnnealingLR scheduler: T_max={T_max}")
    
    elif scheduler_type == 'plateau':
        mode = config.get('mode', 'min')
        factor = config.get('factor', 0.5)
        patience = config.get('patience', 10)
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode=mode,
            factor=factor,
            patience=patience
        )
        print(f"[INFO] Created ReduceLROnPlateau scheduler: mode={mode}, factor={factor}, patience={patience}")
    
    else:
        print(f"[WARNING] Unknown scheduler type: {scheduler_type}. Using StepLR.")
        scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=30, gamma=0.5)
    
    return scheduler


def get_lr(optimizer: optim.Optimizer) -> float:
    """
    Get current learning rate from optimizer.
    
    Args:
        optimizer: Optimizer instance
        
    Returns:
        Current learning rate
    """
    return optimizer.param_groups[0]['lr']


def save_checkpoint(
    checkpoint_path: str,
    epoch: int,
    generator: nn.Module,
    discriminator: nn.Module,
    optimizer_g: optim.Optimizer,
    optimizer_d: optim.Optimizer,
    scheduler_g: Optional[optim.lr_scheduler._LRScheduler],
    scheduler_d: Optional[optim.lr_scheduler._LRScheduler],
    best_psnr: float,
    losses_history: Dict,
    config: Dict
):
    """
    Save training checkpoint.
    
    Args:
        checkpoint_path: Path to save checkpoint
        epoch: Current epoch
        generator: Generator model
        discriminator: Discriminator model
        optimizer_g: Generator optimizer
        optimizer_d: Discriminator optimizer
        scheduler_g: Generator scheduler
        scheduler_d: Discriminator scheduler
        best_psnr: Best PSNR value so far
        losses_history: History of losses
        config: Training configuration
    """
    checkpoint = {
        'epoch': epoch,
        'generator_state_dict': generator.state_dict(),
        'discriminator_state_dict': discriminator.state_dict(),
        'optimizer_g_state_dict': optimizer_g.state_dict(),
        'optimizer_d_state_dict': optimizer_d.state_dict(),
        'best_psnr': best_psnr,
        'losses_history': losses_history,
        'config': config
    }
    
    # Add scheduler states if they exist
    if scheduler_g is not None:
        checkpoint['scheduler_g_state_dict'] = scheduler_g.state_dict()
    if scheduler_d is not None:
        checkpoint['scheduler_d_state_dict'] = scheduler_d.state_dict()
    
    torch.save(checkpoint, checkpoint_path)
    print(f"[INFO] Checkpoint saved: {checkpoint_path}")


def load_checkpoint(
    checkpoint_path: str,
    generator: nn.Module,
    discriminator: nn.Module,
    optimizer_g: optim.Optimizer,
    optimizer_d: optim.Optimizer,
    scheduler_g: Optional[optim.lr_scheduler._LRScheduler] = None,
    scheduler_d: Optional[optim.lr_scheduler._LRScheduler] = None,
    device: torch.device = torch.device('cpu')
) -> Dict:
    """
    Load training checkpoint.
    
    Args:
        checkpoint_path: Path to checkpoint file
        generator: Generator model
        discriminator: Discriminator model
        optimizer_g: Generator optimizer
        optimizer_d: Discriminator optimizer
        scheduler_g: Generator scheduler (optional)
        scheduler_d: Discriminator scheduler (optional)
        device: Device to load checkpoint on
        
    Returns:
        Dictionary with checkpoint information
    """
    checkpoint = torch.load(checkpoint_path, map_location=device)
    
    # Load model states
    generator.load_state_dict(checkpoint['generator_state_dict'])
    discriminator.load_state_dict(checkpoint['discriminator_state_dict'])
    
    # Load optimizer states
    optimizer_g.load_state_dict(checkpoint['optimizer_g_state_dict'])
    optimizer_d.load_state_dict(checkpoint['optimizer_d_state_dict'])
    
    # Load scheduler states if they exist
    if scheduler_g is not None and 'scheduler_g_state_dict' in checkpoint:
        scheduler_g.load_state_dict(checkpoint['scheduler_g_state_dict'])
    if scheduler_d is not None and 'scheduler_d_state_dict' in checkpoint:
        scheduler_d.load_state_dict(checkpoint['scheduler_d_state_dict'])
    
    print(f"[INFO] Checkpoint loaded: {checkpoint_path}")
    print(f"[INFO] Resuming from epoch {checkpoint['epoch']}")
    
    return checkpoint

