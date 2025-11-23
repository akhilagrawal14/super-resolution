"""
Discriminator Network for Super-Resolution GAN

This module implements the Discriminator network for adversarial training.
The discriminator distinguishes between real and generated high-resolution images.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional


def spectral_norm(module: nn.Module) -> nn.Module:
    """
    Apply spectral normalization to a module.
    
    Args:
        module: PyTorch module
        
    Returns:
        Module with spectral normalization
    """
    try:
        return nn.utils.spectral_norm(module)
    except Exception:
        # Fallback if spectral_norm not available
        return module


class DiscriminatorBlock(nn.Module):
    """
    Discriminator block with convolution, batch normalization, and LeakyReLU.
    """
    
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        stride: int = 2,
        use_spectral_norm: bool = False
    ):
        """
        Initialize discriminator block.
        
        Args:
            in_channels: Number of input channels
            out_channels: Number of output channels
            kernel_size: Convolution kernel size
            stride: Convolution stride (2 for downsampling)
            use_spectral_norm: Whether to use spectral normalization
        """
        super(DiscriminatorBlock, self).__init__()
        
        padding = kernel_size // 2
        
        # Convolution layer
        conv = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size,
            stride=stride,
            padding=padding
        )
        
        # Apply spectral normalization if requested
        if use_spectral_norm:
            self.conv = spectral_norm(conv)
        else:
            self.conv = conv
        
        # Batch normalization
        self.bn = nn.BatchNorm2d(out_channels)
        
        # LeakyReLU activation
        self.activation = nn.LeakyReLU(0.2, inplace=True)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through discriminator block.
        
        Args:
            x: Input tensor (B, in_channels, H, W)
            
        Returns:
            Output tensor (B, out_channels, H/stride, W/stride)
        """
        out = self.conv(x)
        out = self.bn(out)
        out = self.activation(out)
        
        return out


class Discriminator(nn.Module):
    """
    Discriminator network for adversarial training.
    
    Architecture:
    HR Image -> Conv Blocks -> Flatten -> Dense Layers -> Probability
    """
    
    def __init__(
        self,
        n_blocks: int = 8,
        n_feats_start: int = 64,
        kernel_size: int = 3,
        use_spectral_norm: bool = True,
        input_channels: int = 3,
        patch_size: Optional[int] = None
    ):
        """
        Initialize discriminator network.
        
        Args:
            n_blocks: Number of discriminator blocks
            n_feats_start: Starting number of feature maps
            kernel_size: Convolution kernel size
            use_spectral_norm: Whether to use spectral normalization
            input_channels: Number of input channels (default: 3 for RGB)
            patch_size: Patch size for patch-based discriminator (None for global)
        """
        super(Discriminator, self).__init__()
        
        self.patch_size = patch_size
        
        # Initial convolution block (no normalization)
        padding = kernel_size // 2
        conv1 = nn.Conv2d(
            input_channels,
            n_feats_start,
            kernel_size,
            stride=1,
            padding=padding
        )
        
        if use_spectral_norm:
            self.initial_conv = spectral_norm(conv1)
        else:
            self.initial_conv = conv1
        
        self.initial_activation = nn.LeakyReLU(0.2, inplace=True)
        
        # Discriminator blocks
        blocks = []
        in_channels = n_feats_start
        out_channels = n_feats_start
        
        for i in range(n_blocks):
            if i > 0:
                out_channels = min(in_channels * 2, 512)  # Cap at 512
            
            stride = 2 if i > 0 else 1  # First block doesn't downsample
            
            blocks.append(
                DiscriminatorBlock(
                    in_channels,
                    out_channels,
                    kernel_size,
                    stride=stride,
                    use_spectral_norm=use_spectral_norm
                )
            )
            
            in_channels = out_channels
        
        self.blocks = nn.Sequential(*blocks)
        
        # Dense layers will be created dynamically based on input size
        self.flatten = nn.Flatten()
        self.activation_fc = nn.LeakyReLU(0.2, inplace=True)
        self.sigmoid = nn.Sigmoid()
        
        # FC layers (will be initialized in forward pass)
        self.fc1 = None
        self.fc2 = None
        self.use_spectral_norm = use_spectral_norm
    
    def _create_fc_layers(self, flattened_size: int, device: torch.device):
        """
        Create fully connected layers based on flattened feature size.
        
        Args:
            flattened_size: Size of flattened features
            device: Device to create layers on
        """
        if self.fc1 is None or self.fc1.in_features != flattened_size:
            self.fc1 = nn.Linear(flattened_size, 1024).to(device)
            
            fc2 = nn.Linear(1024, 1)
            if self.use_spectral_norm:
                self.fc2 = spectral_norm(fc2).to(device)
            else:
                self.fc2 = fc2.to(device)
    
    def forward(self, hr_image: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through discriminator.
        
        Args:
            hr_image: High-resolution image tensor (B, C, H, W)
            
        Returns:
            Probability tensor (B, 1) - probability of being real
        """
        # Initial convolution
        out = self.initial_conv(hr_image)
        out = self.initial_activation(out)
        
        # Discriminator blocks
        out = self.blocks(out)
        
        # Flatten
        out = self.flatten(out)
        
        # Create FC layers if needed
        self._create_fc_layers(out.shape[1], out.device)
        
        # Dense layers
        out = self.fc1(out)
        out = self.activation_fc(out)
        out = self.fc2(out)
        
        # Sigmoid for probability
        probability = self.sigmoid(out)
        
        return probability
    
    def get_num_params(self) -> int:
        """
        Get total number of trainable parameters.
        
        Returns:
            Number of parameters
        """
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

