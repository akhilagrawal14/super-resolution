"""
Metrics Utilities

This module provides functions for calculating image quality metrics
such as PSNR and SSIM.
"""

import torch
import numpy as np
from typing import Union, Tuple

try:
    from skimage.metrics import structural_similarity as ssim
    SKIMAGE_AVAILABLE = True
except ImportError:
    SKIMAGE_AVAILABLE = False
    print("[WARNING] scikit-image not available. SSIM calculation will be disabled.")


def calculate_psnr(
    sr_image: Union[torch.Tensor, np.ndarray],
    hr_image: Union[torch.Tensor, np.ndarray],
    data_range: float = 1.0
) -> float:
    """
    Calculate Peak Signal-to-Noise Ratio (PSNR) between two images.
    
    Args:
        sr_image: Super-resolved image (B, C, H, W) or (H, W, C) in range [0, data_range]
        hr_image: High-resolution target image (B, C, H, W) or (H, W, C) in range [0, data_range]
        data_range: Maximum value of the image (default: 1.0 for normalized images)
        
    Returns:
        PSNR value in dB
    """
    # Convert to numpy if tensor
    if isinstance(sr_image, torch.Tensor):
        sr_image = sr_image.detach().cpu().numpy()
    if isinstance(hr_image, torch.Tensor):
        hr_image = hr_image.detach().cpu().numpy()
    
    # Handle batch dimension
    if sr_image.ndim == 4:  # (B, C, H, W)
        # Calculate PSNR for each image in batch and average
        psnrs = []
        for i in range(sr_image.shape[0]):
            psnr = _calculate_psnr_single(
                sr_image[i], hr_image[i], data_range
            )
            psnrs.append(psnr)
        return np.mean(psnrs)
    else:
        return _calculate_psnr_single(sr_image, hr_image, data_range)


def _calculate_psnr_single(
    sr_image: np.ndarray,
    hr_image: np.ndarray,
    data_range: float
) -> float:
    """
    Calculate PSNR for a single image pair.
    
    Args:
        sr_image: Super-resolved image (C, H, W) or (H, W, C)
        hr_image: High-resolution target image (C, H, W) or (H, W, C)
        data_range: Maximum value of the image
        
    Returns:
        PSNR value in dB
    """
    # Ensure images are in (H, W, C) format
    if sr_image.ndim == 3 and sr_image.shape[0] < sr_image.shape[2]:
        # (C, H, W) -> (H, W, C)
        sr_image = np.transpose(sr_image, (1, 2, 0))
        hr_image = np.transpose(hr_image, (1, 2, 0))
    
    # Calculate MSE
    mse = np.mean((sr_image - hr_image) ** 2)
    
    if mse == 0:
        return float('inf')  # Perfect match
    
    # Calculate PSNR
    psnr = 20 * np.log10(data_range / np.sqrt(mse))
    
    return float(psnr)


def calculate_ssim(
    sr_image: Union[torch.Tensor, np.ndarray],
    hr_image: Union[torch.Tensor, np.ndarray],
    data_range: float = 1.0,
    multichannel: bool = True
) -> float:
    """
    Calculate Structural Similarity Index (SSIM) between two images.
    
    Args:
        sr_image: Super-resolved image (B, C, H, W) or (H, W, C) in range [0, data_range]
        hr_image: High-resolution target image (B, C, H, W) or (H, W, C) in range [0, data_range]
        data_range: Maximum value of the image (default: 1.0 for normalized images)
        multichannel: Whether image is multichannel (default: True for RGB)
        
    Returns:
        SSIM value (0 to 1, higher is better)
    """
    if not SKIMAGE_AVAILABLE:
        print("[WARNING] scikit-image not available. Returning 0.0 for SSIM.")
        return 0.0
    
    # Convert to numpy if tensor
    if isinstance(sr_image, torch.Tensor):
        sr_image = sr_image.detach().cpu().numpy()
    if isinstance(hr_image, torch.Tensor):
        hr_image = hr_image.detach().cpu().numpy()
    
    # Handle batch dimension
    if sr_image.ndim == 4:  # (B, C, H, W)
        # Calculate SSIM for each image in batch and average
        ssims = []
        for i in range(sr_image.shape[0]):
            ssim_val = _calculate_ssim_single(
                sr_image[i], hr_image[i], data_range, multichannel
            )
            ssims.append(ssim_val)
        return np.mean(ssims)
    else:
        return _calculate_ssim_single(sr_image, hr_image, data_range, multichannel)


def _calculate_ssim_single(
    sr_image: np.ndarray,
    hr_image: np.ndarray,
    data_range: float,
    multichannel: bool
) -> float:
    """
    Calculate SSIM for a single image pair.
    
    Args:
        sr_image: Super-resolved image (C, H, W) or (H, W, C)
        hr_image: High-resolution target image (C, H, W) or (H, W, C)
        data_range: Maximum value of the image
        multichannel: Whether image is multichannel
        
    Returns:
        SSIM value (0 to 1)
    """
    # Ensure images are in (H, W, C) format
    if sr_image.ndim == 3 and sr_image.shape[0] < sr_image.shape[2]:
        # (C, H, W) -> (H, W, C)
        sr_image = np.transpose(sr_image, (1, 2, 0))
        hr_image = np.transpose(hr_image, (1, 2, 0))
    
    # Calculate SSIM
    # Handle different scikit-image versions
    try:
        # Newer version (channel_axis parameter)
        ssim_val = ssim(
            hr_image,
            sr_image,
            data_range=data_range,
            channel_axis=-1 if multichannel else None
        )
    except TypeError:
        # Older version (multichannel parameter)
        ssim_val = ssim(
            hr_image,
            sr_image,
            data_range=data_range,
            multichannel=multichannel
        )
    
    return float(ssim_val)


def tensor_to_image(tensor: torch.Tensor) -> np.ndarray:
    """
    Convert PyTorch tensor to numpy image.
    
    Args:
        tensor: Image tensor (C, H, W) or (B, C, H, W) in range [0, 1] or [-1, 1]
        
    Returns:
        Numpy array (H, W, C) or (B, H, W, C) in range [0, 255]
    """
    # Detach and move to CPU
    if isinstance(tensor, torch.Tensor):
        tensor = tensor.detach().cpu()
    
    # Handle batch dimension
    if tensor.ndim == 4:
        # (B, C, H, W) -> (B, H, W, C)
        tensor = tensor.permute(0, 2, 3, 1)
        images = []
        for i in range(tensor.shape[0]):
            img = _tensor_to_image_single(tensor[i])
            images.append(img)
        return np.stack(images)
    else:
        # (C, H, W) -> (H, W, C)
        if tensor.ndim == 3:
            tensor = tensor.permute(1, 2, 0)
        return _tensor_to_image_single(tensor)


def _tensor_to_image_single(tensor: torch.Tensor) -> np.ndarray:
    """
    Convert single image tensor to numpy.
    
    Args:
        tensor: Image tensor (H, W, C) in range [0, 1] or [-1, 1]
        
    Returns:
        Numpy array (H, W, C) in range [0, 255]
    """
    # Convert to numpy
    img = tensor.numpy()
    
    # Handle different ranges
    if img.min() < 0:
        # Range [-1, 1] -> [0, 1]
        img = (img + 1) / 2.0
    
    # Clamp to [0, 1]
    img = np.clip(img, 0, 1)
    
    # Convert to [0, 255]
    img = (img * 255).astype(np.uint8)
    
    return img

