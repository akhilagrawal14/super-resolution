"""
Validation Script for Degradation Pipeline and Dataset

This script validates the on-the-fly LR generation by:
1. Loading a batch of HR images
2. Generating LR images using degradation pipeline
3. Visualizing and saving LR/HR pairs
4. Checking image dimensions and statistics
"""

import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(project_root))

import torch
import numpy as np
import matplotlib.pyplot as plt
import argparse
from PIL import Image
import cv2
from typing import Optional

from src.data import get_train_loader, get_val_loader, SuperResolutionDataset
from src.utils.config import get_degradation_config


def tensor_to_image(tensor: torch.Tensor) -> np.ndarray:
    """
    Convert PyTorch tensor to numpy image.
    
    Args:
        tensor: Tensor in format (C, H, W) or (B, C, H, W), range [0, 1]
        
    Returns:
        Numpy array in format (H, W, C), range [0, 255]
    """
    # Handle batch dimension
    if len(tensor.shape) == 4:
        tensor = tensor[0]  # Take first image
    
    # Convert to numpy
    img = tensor.detach().cpu().numpy()
    
    # Convert CHW to HWC
    if len(img.shape) == 3:
        img = np.transpose(img, (1, 2, 0))
    
    # Denormalize from [0, 1] to [0, 255]
    img = (img * 255.0).clip(0, 255).astype(np.uint8)
    
    return img


def visualize_batch(
    lr_batch: torch.Tensor,
    hr_batch: torch.Tensor,
    save_dir: Path,
    batch_idx: int = 0,
    num_samples: int = 4
):
    """
    Visualize and save LR/HR pairs from a batch.
    
    Args:
        lr_batch: Batch of LR images (B, C, H, W)
        hr_batch: Batch of HR images (B, C, H, W)
        save_dir: Directory to save visualizations
        batch_idx: Batch index for naming
        num_samples: Number of samples to visualize
    """
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    
    batch_size = min(lr_batch.shape[0], num_samples)
    
    # Create figure with subplots
    fig, axes = plt.subplots(batch_size, 2, figsize=(10, 5 * batch_size))
    
    if batch_size == 1:
        axes = axes.reshape(1, -1)
    
    for i in range(batch_size):
        # Convert tensors to images
        lr_img = tensor_to_image(lr_batch[i])
        hr_img = tensor_to_image(hr_batch[i])
        
        # Display LR image
        axes[i, 0].imshow(lr_img)
        axes[i, 0].set_title(f'LR Image {i+1}\nSize: {lr_img.shape[1]}x{lr_img.shape[0]}')
        axes[i, 0].axis('off')
        
        # Display HR image
        axes[i, 1].imshow(hr_img)
        axes[i, 1].set_title(f'HR Image {i+1}\nSize: {hr_img.shape[1]}x{hr_img.shape[0]}')
        axes[i, 1].axis('off')
        
        # Save individual pairs
        pair_dir = save_dir / f"pair_{batch_idx}_{i}"
        pair_dir.mkdir(exist_ok=True)
        
        Image.fromarray(lr_img).save(pair_dir / "lr.png")
        Image.fromarray(hr_img).save(pair_dir / "hr.png")
    
    plt.tight_layout()
    plt.savefig(save_dir / f"batch_{batch_idx}_comparison.png", dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"[INFO] Saved visualization for batch {batch_idx} to {save_dir}")


def validate_dimensions(lr_batch: torch.Tensor, hr_batch: torch.Tensor, scale_factor: int = 2):
    """
    Validate that LR images are correctly downscaled.
    
    Args:
        lr_batch: Batch of LR images (B, C, H, W)
        hr_batch: Batch of HR images (B, C, H, W)
        scale_factor: Expected downscaling factor
    """
    print("\n" + "="*60)
    print("DIMENSION VALIDATION")
    print("="*60)
    
    batch_size = lr_batch.shape[0]
    errors = []
    
    for i in range(batch_size):
        lr_h, lr_w = lr_batch[i].shape[1], lr_batch[i].shape[2]
        hr_h, hr_w = hr_batch[i].shape[1], hr_batch[i].shape[2]
        
        expected_lr_h = hr_h // scale_factor
        expected_lr_w = hr_w // scale_factor
        
        if lr_h != expected_lr_h or lr_w != expected_lr_w:
            errors.append({
                'index': i,
                'lr_size': (lr_h, lr_w),
                'hr_size': (hr_h, hr_w),
                'expected_lr': (expected_lr_h, expected_lr_w)
            })
        
        print(f"Sample {i+1}:")
        print(f"  HR: {hr_h}x{hr_w}")
        print(f"  LR: {lr_h}x{lr_w} (expected: {expected_lr_h}x{expected_lr_w})")
        print(f"  Scale factor: {hr_h/lr_h:.2f}x (expected: {scale_factor}x)")
    
    if errors:
        print("\n[WARNING] ERRORS FOUND:")
        for error in errors:
            print(f"  Sample {error['index']}: Size mismatch!")
    else:
        print("\n[PASS] All dimensions are correct!")
    
    print("="*60 + "\n")
    
    return len(errors) == 0


def validate_tensor_properties(lr_batch: torch.Tensor, hr_batch: torch.Tensor):
    """
    Validate tensor properties (dtype, range, etc.).
    
    Args:
        lr_batch: Batch of LR images
        hr_batch: Batch of HR images
    """
    print("\n" + "="*60)
    print("TENSOR PROPERTIES VALIDATION")
    print("="*60)
    
    print(f"LR Batch:")
    print(f"  Shape: {lr_batch.shape}")
    print(f"  Dtype: {lr_batch.dtype}")
    print(f"  Min: {lr_batch.min().item():.4f}")
    print(f"  Max: {lr_batch.max().item():.4f}")
    print(f"  Mean: {lr_batch.mean().item():.4f}")
    
    print(f"\nHR Batch:")
    print(f"  Shape: {hr_batch.shape}")
    print(f"  Dtype: {hr_batch.dtype}")
    print(f"  Min: {hr_batch.min().item():.4f}")
    print(f"  Max: {hr_batch.max().item():.4f}")
    print(f"  Mean: {hr_batch.mean().item():.4f}")
    
    # Check if values are in [0, 1] range
    lr_in_range = (lr_batch.min() >= 0.0) and (lr_batch.max() <= 1.0)
    hr_in_range = (hr_batch.min() >= 0.0) and (hr_batch.max() <= 1.0)
    
    print(f"\nRange Check:")
    print(f"  LR in [0, 1]: {lr_in_range}")
    print(f"  HR in [0, 1]: {hr_in_range}")
    
    if lr_in_range and hr_in_range:
        print("\n[PASS] All tensors are properly normalized!")
    else:
        print("\n[WARNING] Some tensors are outside [0, 1] range!")
    
    print("="*60 + "\n")
    
    return lr_in_range and hr_in_range


def test_degradation_pipeline(
    hr_dir: Path,
    output_dir: Path,
    batch_size: int = 4,
    num_batches: int = 1,
    patch_size: Optional[int] = None,
    scale_factor: int = 2,
    use_val_loader: bool = False,
    degradation_config: Optional[dict] = None
):
    """
    Test the degradation pipeline with a batch of images.
    
    Args:
        hr_dir: Directory containing HR images
        output_dir: Directory to save validation results
        batch_size: Batch size for testing
        num_batches: Number of batches to test
        patch_size: Patch size (None for full images)
        scale_factor: Downscaling factor
        use_val_loader: If True, use validation loader (fixed degradation)
        degradation_config: Degradation configuration dict
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"[INFO] Testing degradation pipeline")
    print(f"[INFO] HR Directory: {hr_dir}")
    print(f"[INFO] Output Directory: {output_dir}")
    print(f"[INFO] Batch Size: {batch_size}")
    print(f"[INFO] Scale Factor: {scale_factor}")
    print(f"[INFO] Patch Size: {patch_size if patch_size else 'Full images'}")
    print(f"[INFO] Degradation Type: {'Fixed (validation)' if use_val_loader else 'Random (training)'}")
    
    # Create data loader
    if use_val_loader:
        loader = get_val_loader(
            hr_dir=hr_dir,
            batch_size=batch_size,
            num_workers=0,  # Use 0 for debugging
            scale_factor=scale_factor,
            degradation_config=degradation_config
        )
    else:
        loader = get_train_loader(
            hr_dir=hr_dir,
            batch_size=batch_size,
            num_workers=0,  # Use 0 for debugging
            patch_size=patch_size,
            scale_factor=scale_factor,
            degradation_config=degradation_config
        )
    
    print(f"[INFO] Dataset size: {len(loader.dataset)} images")
    print(f"[INFO] Number of batches: {len(loader)}\n")
    
    # Test batches
    all_dimensions_valid = True
    all_tensors_valid = True
    
    for batch_idx, (lr_batch, hr_batch) in enumerate(loader):
        if batch_idx >= num_batches:
            break
        
        print(f"\n{'='*60}")
        print(f"BATCH {batch_idx + 1}")
        print(f"{'='*60}")
        
        # Validate dimensions
        dims_valid = validate_dimensions(lr_batch, hr_batch, scale_factor)
        all_dimensions_valid = all_dimensions_valid and dims_valid
        
        # Validate tensor properties
        tensors_valid = validate_tensor_properties(lr_batch, hr_batch)
        all_tensors_valid = all_tensors_valid and tensors_valid
        
        # Visualize and save
        visualize_batch(
            lr_batch,
            hr_batch,
            save_dir=output_dir,
            batch_idx=batch_idx,
            num_samples=batch_size
        )
    
    # Summary
    print("\n" + "="*60)
    print("VALIDATION SUMMARY")
    print("="*60)
    print(f"Dimensions Valid: {'[PASS]' if all_dimensions_valid else '[FAIL]'}")
    print(f"Tensor Properties Valid: {'[PASS]' if all_tensors_valid else '[FAIL]'}")
    print(f"Output saved to: {output_dir}")
    print("="*60 + "\n")
    
    return all_dimensions_valid and all_tensors_valid


def main():
    parser = argparse.ArgumentParser(
        description='Validate degradation pipeline and dataset'
    )
    parser.add_argument(
        '--hr_dir',
        type=str,
        required=True,
        help='Directory containing HR images'
    )
    parser.add_argument(
        '--output_dir',
        type=str,
        default='validation_output',
        help='Directory to save validation results'
    )
    parser.add_argument(
        '--batch_size',
        type=int,
        default=4,
        help='Batch size for testing'
    )
    parser.add_argument(
        '--num_batches',
        type=int,
        default=1,
        help='Number of batches to test'
    )
    parser.add_argument(
        '--patch_size',
        type=int,
        default=None,
        help='Patch size (None for full images)'
    )
    parser.add_argument(
        '--scale_factor',
        type=int,
        default=2,
        help='Downscaling factor'
    )
    parser.add_argument(
        '--val_mode',
        action='store_true',
        help='Use validation loader (fixed degradation)'
    )
    parser.add_argument(
        '--config',
        type=str,
        default=None,
        help='Path to degradation config YAML'
    )
    parser.add_argument(
        '--preset',
        type=str,
        default=None,
        choices=['light', 'medium', 'heavy'],
        help='Degradation preset to use'
    )
    
    args = parser.parse_args()
    
    # Load degradation config if specified
    degradation_config = None
    if args.config or args.preset:
        degradation_config = get_degradation_config(
            config_path=args.config,
            preset=args.preset
        )
        print(f"[INFO] Using degradation config: {args.preset or args.config}")
    
    # Run validation
    success = test_degradation_pipeline(
        hr_dir=Path(args.hr_dir),
        output_dir=Path(args.output_dir),
        batch_size=args.batch_size,
        num_batches=args.num_batches,
        patch_size=args.patch_size,
        scale_factor=args.scale_factor,
        use_val_loader=args.val_mode,
        degradation_config=degradation_config
    )
    
    if success:
        print("[SUCCESS] All validations passed!")
        exit(0)
    else:
        print("[ERROR] Some validations failed!")
        exit(1)


if __name__ == "__main__":
    main()

