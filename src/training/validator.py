"""
Validation Module

This module implements the validation loop for evaluating the model
on the validation set and calculating metrics.
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from pathlib import Path
from typing import Dict, Optional
import numpy as np
from tqdm import tqdm

from src.utils.metrics import calculate_psnr, calculate_ssim, tensor_to_image
from PIL import Image


class Validator:
    """
    Validator for super-resolution model evaluation.
    """
    
    def __init__(
        self,
        generator: nn.Module,
        val_loader: DataLoader,
        device: torch.device,
        save_dir: Optional[Path] = None,
        save_images: bool = True,
        num_samples: int = 5
    ):
        """
        Initialize validator.
        
        Args:
            generator: Generator model
            val_loader: Validation data loader
            device: Device to run validation on
            save_dir: Directory to save validation images
            save_images: Whether to save sample images
            num_samples: Number of sample images to save
        """
        self.generator = generator
        self.val_loader = val_loader
        self.device = device
        self.save_dir = Path(save_dir) if save_dir else None
        self.save_images = save_images
        self.num_samples = num_samples
        
        if self.save_dir and self.save_images:
            self.save_dir.mkdir(parents=True, exist_ok=True)
    
    def validate(self, epoch: int = 0) -> Dict[str, float]:
        """
        Run validation on validation set.
        
        Args:
            epoch: Current epoch number
            
        Returns:
            Dictionary with validation metrics
        """
        self.generator.eval()
        
        total_psnr = 0.0
        total_ssim = 0.0
        num_batches = 0
        samples_saved = 0
        
        with torch.no_grad():
            for batch_idx, (lr_images, hr_images) in enumerate(tqdm(self.val_loader, desc="Validating")):
                # Move to device
                lr_images = lr_images.to(self.device)
                hr_images = hr_images.to(self.device)
                
                # Generate SR images
                sr_images = self.generator(lr_images)
                
                # Clamp to [0, 1] range
                sr_images = torch.clamp(sr_images, 0, 1)
                hr_images = torch.clamp(hr_images, 0, 1)
                
                # Calculate metrics for each image in batch
                batch_size = sr_images.shape[0]
                for i in range(batch_size):
                    sr_img = sr_images[i]
                    hr_img = hr_images[i]
                    lr_img = lr_images[i]
                    
                    # Calculate PSNR and SSIM
                    psnr = calculate_psnr(sr_img, hr_img, data_range=1.0)
                    ssim_val = calculate_ssim(sr_img, hr_img, data_range=1.0)
                    
                    total_psnr += psnr
                    total_ssim += ssim_val
                    
                    # Save sample images
                    if self.save_images and samples_saved < self.num_samples:
                        self._save_sample(
                            lr_img, sr_img, hr_img,
                            epoch, batch_idx * batch_size + i
                        )
                        samples_saved += 1
                
                num_batches += batch_size
        
        # Calculate averages
        avg_psnr = total_psnr / num_batches if num_batches > 0 else 0.0
        avg_ssim = total_ssim / num_batches if num_batches > 0 else 0.0
        
        metrics = {
            'psnr': avg_psnr,
            'ssim': avg_ssim,
            'num_samples': num_batches
        }
        
        return metrics
    
    def _save_sample(
        self,
        lr_image: torch.Tensor,
        sr_image: torch.Tensor,
        hr_image: torch.Tensor,
        epoch: int,
        sample_idx: int
    ):
        """
        Save sample validation images.
        
        Args:
            lr_image: Low-resolution image tensor
            sr_image: Super-resolved image tensor
            hr_image: High-resolution target image tensor
            epoch: Current epoch
            sample_idx: Sample index
        """
        if self.save_dir is None:
            return
        
        # Convert to numpy images
        lr_img = tensor_to_image(lr_image)
        sr_img = tensor_to_image(sr_image)
        hr_img = tensor_to_image(hr_image)
        
        # Upscale LR for visualization (using interpolation)
        from PIL import Image as PILImage
        lr_pil = PILImage.fromarray(lr_img)
        lr_upscaled = lr_pil.resize((hr_img.shape[1], hr_img.shape[0]), PILImage.BICUBIC)
        lr_upscaled = np.array(lr_upscaled)
        
        # Create comparison image (LR | SR | HR)
        h, w = hr_img.shape[:2]
        comparison = np.zeros((h, w * 3, 3), dtype=np.uint8)
        comparison[:, :w] = lr_upscaled
        comparison[:, w:2*w] = sr_img
        comparison[:, 2*w:] = hr_img
        
        # Save comparison image
        save_path = self.save_dir / f"epoch_{epoch:04d}_sample_{sample_idx:04d}.png"
        PILImage.fromarray(comparison).save(save_path)
        
        # Also save individual images
        (self.save_dir / "individual").mkdir(exist_ok=True)
        PILImage.fromarray(lr_upscaled).save(
            self.save_dir / "individual" / f"epoch_{epoch:04d}_sample_{sample_idx:04d}_lr.png"
        )
        PILImage.fromarray(sr_img).save(
            self.save_dir / "individual" / f"epoch_{epoch:04d}_sample_{sample_idx:04d}_sr.png"
        )
        PILImage.fromarray(hr_img).save(
            self.save_dir / "individual" / f"epoch_{epoch:04d}_sample_{sample_idx:04d}_hr.png"
        )

