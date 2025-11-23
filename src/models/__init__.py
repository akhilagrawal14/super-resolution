"""
Models module for super-resolution project.

Contains Generator and Discriminator networks for SRGAN-based super-resolution.
"""

from .generator import Generator, ResidualBlock, UpsamplingBlock
from .discriminator import Discriminator, DiscriminatorBlock
from .losses import (
    VGGFeatureExtractor,
    PerceptualLoss,
    AdversarialLoss,
    PixelLoss,
    TotalLoss
)
from .utils import (
    init_weights,
    count_parameters,
    get_model_summary,
    load_pretrained,
    create_generator_from_config,
    create_discriminator_from_config,
    create_total_loss_from_config
)

__all__ = [
    'Generator',
    'ResidualBlock',
    'UpsamplingBlock',
    'Discriminator',
    'DiscriminatorBlock',
    'VGGFeatureExtractor',
    'PerceptualLoss',
    'AdversarialLoss',
    'PixelLoss',
    'TotalLoss',
    'init_weights',
    'count_parameters',
    'get_model_summary',
    'load_pretrained',
    'create_generator_from_config',
    'create_discriminator_from_config',
    'create_total_loss_from_config'
]

