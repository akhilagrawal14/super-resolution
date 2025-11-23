"""
Model Utilities

This module provides utility functions for model initialization, parameter counting,
and other model-related operations.
"""

import torch
import torch.nn as nn
from typing import Optional


def init_weights(
    module: nn.Module,
    init_type: str = 'xavier',
    init_gain: float = 0.02
):
    """
    Initialize weights of a neural network module.
    
    Args:
        module: PyTorch module to initialize
        init_type: Initialization type ('xavier', 'kaiming', 'normal', 'orthogonal')
        init_gain: Gain for initialization
    """
    classname = module.__class__.__name__
    
    if hasattr(module, 'weight') and (classname.find('Conv') != -1 or classname.find('Linear') != -1):
        if init_type == 'xavier':
            nn.init.xavier_uniform_(module.weight.data, gain=init_gain)
        elif init_type == 'kaiming':
            nn.init.kaiming_uniform_(module.weight.data, a=0, mode='fan_in', nonlinearity='relu')
        elif init_type == 'normal':
            nn.init.normal_(module.weight.data, 0.0, init_gain)
        elif init_type == 'orthogonal':
            nn.init.orthogonal_(module.weight.data, gain=init_gain)
        else:
            raise ValueError(f"Unknown initialization type: {init_type}")
        
        if hasattr(module, 'bias') and module.bias is not None:
            nn.init.constant_(module.bias.data, 0.0)
    
    elif classname.find('BatchNorm') != -1:
        nn.init.normal_(module.weight.data, 1.0, init_gain)
        nn.init.constant_(module.bias.data, 0.0)


def count_parameters(model: nn.Module) -> int:
    """
    Count the number of trainable parameters in a model.
    
    Args:
        model: PyTorch model
        
    Returns:
        Number of trainable parameters
    """
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def get_model_summary(model: nn.Module, input_size: tuple = (1, 3, 64, 64)) -> str:
    """
    Get a summary of the model architecture.
    
    Args:
        model: PyTorch model
        input_size: Input tensor size (B, C, H, W)
        
    Returns:
        Model summary string
    """
    summary = []
    summary.append("=" * 60)
    summary.append("MODEL SUMMARY")
    summary.append("=" * 60)
    summary.append(f"Model: {model.__class__.__name__}")
    summary.append(f"Total Parameters: {count_parameters(model):,}")
    summary.append("")
    summary.append("Architecture:")
    summary.append(str(model))
    summary.append("=" * 60)
    
    return "\n".join(summary)


def load_pretrained(
    model: nn.Module,
    checkpoint_path: str,
    strict: bool = True,
    map_location: Optional[str] = None
) -> nn.Module:
    """
    Load pretrained weights into a model.
    
    Args:
        model: PyTorch model
        checkpoint_path: Path to checkpoint file
        strict: Whether to strictly enforce that the keys match
        map_location: Device to map the checkpoint to
        
    Returns:
        Model with loaded weights
    """
    checkpoint = torch.load(checkpoint_path, map_location=map_location)
    
    if 'state_dict' in checkpoint:
        state_dict = checkpoint['state_dict']
    elif 'model_state_dict' in checkpoint:
        state_dict = checkpoint['model_state_dict']
    else:
        state_dict = checkpoint
    
    model.load_state_dict(state_dict, strict=strict)
    
    return model


def create_generator_from_config(config: dict, init_weights_flag: bool = True) -> nn.Module:
    """
    Create a Generator model from configuration dictionary.
    
    Args:
        config: Configuration dictionary with 'generator' key
        init_weights_flag: Whether to initialize weights
        
    Returns:
        Generator model
    """
    from .generator import Generator
    
    gen_config = config.get('generator', {})
    
    # Filter supported parameters
    supported_params = {
        'n_feats', 'n_residual_blocks', 'kernel_size', 'upsampling_type',
        'scale_factor', 'norm_type', 'activation', 'input_channels', 'output_channels'
    }
    gen_config_filtered = {k: v for k, v in gen_config.items() if k in supported_params}
    
    generator = Generator(**gen_config_filtered)
    
    if init_weights_flag:
        init_type = config.get('model', {}).get('init_type', 'xavier')
        init_gain = config.get('model', {}).get('init_gain', 0.02)
        generator.apply(lambda m: init_weights(m, init_type=init_type, init_gain=init_gain))
    
    return generator


def create_discriminator_from_config(config: dict, init_weights_flag: bool = True) -> nn.Module:
    """
    Create a Discriminator model from configuration dictionary.
    
    Args:
        config: Configuration dictionary with 'discriminator' key
        init_weights_flag: Whether to initialize weights
        
    Returns:
        Discriminator model
    """
    from .discriminator import Discriminator
    
    disc_config = config.get('discriminator', {})
    
    # Filter supported parameters
    supported_params = {
        'n_blocks', 'n_feats_start', 'kernel_size', 'use_spectral_norm',
        'input_channels', 'patch_size'
    }
    disc_config_filtered = {k: v for k, v in disc_config.items() if k in supported_params}
    
    discriminator = Discriminator(**disc_config_filtered)
    
    if init_weights_flag:
        init_type = config.get('model', {}).get('init_type', 'xavier')
        init_gain = config.get('model', {}).get('init_gain', 0.02)
        discriminator.apply(lambda m: init_weights(m, init_type=init_type, init_gain=init_gain))
    
    return discriminator


def create_total_loss_from_config(config: dict) -> nn.Module:
    """
    Create a TotalLoss model from configuration dictionary.
    
    Args:
        config: Configuration dictionary with 'losses' key
        
    Returns:
        TotalLoss model
    """
    from .losses import TotalLoss
    
    losses_config = config.get('losses', {})
    
    # Extract weights
    perceptual_config = losses_config.get('perceptual', {})
    adversarial_config = losses_config.get('adversarial', {})
    pixel_config = losses_config.get('pixel', {})
    
    perceptual_weight = perceptual_config.get('weight', 1.0) if perceptual_config.get('enabled', True) else 0.0
    adversarial_weight = adversarial_config.get('weight', 0.001) if adversarial_config.get('enabled', True) else 0.0
    pixel_weight = pixel_config.get('weight', 0.0) if pixel_config.get('enabled', False) else 0.0
    
    # Filter supported parameters
    perceptual_supported = {'vgg_type', 'layer_name', 'loss_type', 'normalize_features'}
    perceptual_config_filtered = {k: v for k, v in perceptual_config.items() if k in perceptual_supported}
    
    adversarial_supported = {'loss_type', 'label_smoothing', 'target_real', 'target_fake'}
    adversarial_config_filtered = {k: v for k, v in adversarial_config.items() if k in adversarial_supported}
    
    pixel_supported = {'loss_type'}
    pixel_config_filtered = {k: v for k, v in pixel_config.items() if k in pixel_supported}
    
    total_loss = TotalLoss(
        perceptual_weight=perceptual_weight,
        adversarial_weight=adversarial_weight,
        pixel_weight=pixel_weight,
        perceptual_config=perceptual_config_filtered,
        adversarial_config=adversarial_config_filtered,
        pixel_config=pixel_config_filtered if pixel_weight > 0.0 else None
    )
    
    return total_loss

