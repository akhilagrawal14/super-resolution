"""
Generator Network for Super-Resolution

This module implements the Generator network inspired by SRGAN architecture.
The generator takes low-resolution images and upscales them to high-resolution.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional


class ResidualBlock(nn.Module):
    """
    Residual block with two convolutions, batch normalization, and PReLU.
    
    Architecture:
    Input -> Conv -> BN -> PReLU -> Conv -> BN -> Add -> Output
    """
    
    def __init__(
        self,
        n_feats: int = 64,
        kernel_size: int = 3,
        norm_type: str = 'batch',
        activation: str = 'prelu'
    ):
        """
        Initialize residual block.
        
        Args:
            n_feats: Number of feature maps
            kernel_size: Convolution kernel size
            norm_type: Normalization type ('batch', 'instance', 'none')
            activation: Activation type ('prelu', 'relu', 'leakyrelu')
        """
        super(ResidualBlock, self).__init__()
        
        padding = kernel_size // 2
        
        # First convolution
        self.conv1 = nn.Conv2d(n_feats, n_feats, kernel_size, padding=padding)
        
        # Normalization
        if norm_type == 'batch':
            self.norm1 = nn.BatchNorm2d(n_feats)
        elif norm_type == 'instance':
            self.norm1 = nn.InstanceNorm2d(n_feats)
        else:
            self.norm1 = nn.Identity()
        
        # Activation
        if activation == 'prelu':
            self.activation1 = nn.PReLU()
        elif activation == 'relu':
            self.activation1 = nn.ReLU(inplace=True)
        elif activation == 'leakyrelu':
            self.activation1 = nn.LeakyReLU(0.2, inplace=True)
        else:
            self.activation1 = nn.Identity()
        
        # Second convolution
        self.conv2 = nn.Conv2d(n_feats, n_feats, kernel_size, padding=padding)
        
        # Normalization
        if norm_type == 'batch':
            self.norm2 = nn.BatchNorm2d(n_feats)
        elif norm_type == 'instance':
            self.norm2 = nn.InstanceNorm2d(n_feats)
        else:
            self.norm2 = nn.Identity()
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through residual block.
        
        Args:
            x: Input tensor (B, n_feats, H, W)
            
        Returns:
            Output tensor (B, n_feats, H, W)
        """
        residual = x
        
        out = self.conv1(x)
        out = self.norm1(out)
        out = self.activation1(out)
        
        out = self.conv2(out)
        out = self.norm2(out)
        
        # Residual connection
        out = out + residual
        
        return out


class UpsamplingBlock(nn.Module):
    """
    Upsampling block using PixelShuffle, Transposed Convolution, or Interpolation.
    """
    
    def __init__(
        self,
        n_feats: int,
        scale_factor: int = 2,
        upsampling_type: str = 'pixelshuffle'
    ):
        """
        Initialize upsampling block.
        
        Args:
            n_feats: Number of feature maps
            scale_factor: Upscaling factor
            upsampling_type: 'pixelshuffle', 'transpose', or 'interpolation'
        """
        super(UpsamplingBlock, self).__init__()
        
        self.scale_factor = scale_factor
        self.upsampling_type = upsampling_type
        
        if upsampling_type == 'pixelshuffle':
            # Sub-pixel convolution (PixelShuffle)
            self.conv = nn.Conv2d(
                n_feats,
                n_feats * scale_factor * scale_factor,
                kernel_size=3,
                padding=1
            )
            self.pixel_shuffle = nn.PixelShuffle(scale_factor)
            
        elif upsampling_type == 'transpose':
            # Transposed convolution
            self.conv = nn.ConvTranspose2d(
                n_feats,
                n_feats,
                kernel_size=4,
                stride=scale_factor,
                padding=1
            )
            self.pixel_shuffle = nn.Identity()
            
        elif upsampling_type == 'interpolation':
            # Interpolation + convolution
            self.conv = nn.Conv2d(
                n_feats,
                n_feats,
                kernel_size=3,
                padding=1
            )
            self.pixel_shuffle = nn.Identity()
        else:
            raise ValueError(f"Unknown upsampling type: {upsampling_type}")
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through upsampling block.
        
        Args:
            x: Input tensor (B, n_feats, H, W)
            
        Returns:
            Upsampled tensor (B, n_feats, H*scale, W*scale)
        """
        if self.upsampling_type == 'interpolation':
            # Interpolate first, then convolve
            x = F.interpolate(
                x,
                scale_factor=self.scale_factor,
                mode='bilinear',
                align_corners=False
            )
        
        out = self.conv(x)
        out = self.pixel_shuffle(out)
        
        return out


class Generator(nn.Module):
    """
    Generator network for super-resolution.
    
    Architecture:
    LR Image -> Initial Conv -> Residual Blocks -> Upsampling -> Final Conv -> HR Image
    """
    
    def __init__(
        self,
        n_feats: int = 64,
        n_residual_blocks: int = 16,
        kernel_size: int = 3,
        upsampling_type: str = 'pixelshuffle',
        scale_factor: int = 2,
        norm_type: str = 'batch',
        activation: str = 'prelu',
        input_channels: int = 3,
        output_channels: int = 3
    ):
        """
        Initialize generator network.
        
        Args:
            n_feats: Number of feature maps
            n_residual_blocks: Number of residual blocks
            kernel_size: Convolution kernel size
            upsampling_type: Upsampling method ('pixelshuffle', 'transpose', 'interpolation')
            scale_factor: Upscaling factor
            norm_type: Normalization type ('batch', 'instance', 'none')
            activation: Activation type ('prelu', 'relu', 'leakyrelu')
            input_channels: Number of input channels (default: 3 for RGB)
            output_channels: Number of output channels (default: 3 for RGB)
        """
        super(Generator, self).__init__()
        
        self.scale_factor = scale_factor
        
        # Initial convolution block
        padding = kernel_size // 2
        self.initial_conv = nn.Conv2d(
            input_channels,
            n_feats,
            kernel_size,
            padding=padding
        )
        
        # Activation for initial conv
        if activation == 'prelu':
            self.initial_activation = nn.PReLU()
        elif activation == 'relu':
            self.initial_activation = nn.ReLU(inplace=True)
        elif activation == 'leakyrelu':
            self.initial_activation = nn.LeakyReLU(0.2, inplace=True)
        else:
            self.initial_activation = nn.Identity()
        
        # Residual blocks
        self.residual_blocks = nn.Sequential(
            *[ResidualBlock(n_feats, kernel_size, norm_type, activation)
              for _ in range(n_residual_blocks)]
        )
        
        # Upsampling block
        self.upsampling = UpsamplingBlock(n_feats, scale_factor, upsampling_type)
        
        # Final convolution block
        self.final_conv = nn.Conv2d(
            n_feats,
            output_channels,
            kernel_size,
            padding=padding
        )
    
    def forward(self, lr_image: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through generator.
        
        Args:
            lr_image: Low-resolution image tensor (B, C, H, W)
            
        Returns:
            High-resolution image tensor (B, C, H*scale_factor, W*scale_factor)
        """
        # Initial convolution
        out = self.initial_conv(lr_image)
        out = self.initial_activation(out)
        
        # Residual blocks
        out = self.residual_blocks(out)
        
        # Upsampling
        out = self.upsampling(out)
        
        # Final convolution
        hr_image = self.final_conv(out)
        
        return hr_image
    
    def get_num_params(self) -> int:
        """
        Get total number of trainable parameters.
        
        Returns:
            Number of parameters
        """
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

