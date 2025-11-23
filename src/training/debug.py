"""
Training Debugging Utilities

This module provides utilities for debugging training issues,
including loss checking, gradient monitoring, and data validation.
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from typing import Dict, List, Optional
import numpy as np


def check_losses_for_nan_inf(losses: Dict[str, torch.Tensor]) -> Dict[str, bool]:
    """
    Check if any losses contain NaN or Inf values.
    
    Args:
        losses: Dictionary of loss tensors
        
    Returns:
        Dictionary with flags indicating NaN/Inf presence
    """
    issues = {}
    
    for name, loss in losses.items():
        if isinstance(loss, torch.Tensor):
            has_nan = torch.isnan(loss).any().item()
            has_inf = torch.isinf(loss).any().item()
            issues[f'{name}_nan'] = has_nan
            issues[f'{name}_inf'] = has_inf
            
            if has_nan or has_inf:
                print(f"[WARNING] Loss '{name}' contains NaN: {has_nan}, Inf: {has_inf}")
        elif isinstance(loss, (int, float)):
            has_nan = np.isnan(loss)
            has_inf = np.isinf(loss)
            issues[f'{name}_nan'] = has_nan
            issues[f'{name}_inf'] = has_inf
            
            if has_nan or has_inf:
                print(f"[WARNING] Loss '{name}' contains NaN: {has_nan}, Inf: {has_inf}")
    
    return issues


def check_gradient_norms(
    model: nn.Module,
    max_norm: float = 10.0,
    verbose: bool = True
) -> Dict[str, float]:
    """
    Check gradient norms for a model.
    
    Args:
        model: PyTorch model
        max_norm: Maximum expected gradient norm
        verbose: Whether to print warnings
        
    Returns:
        Dictionary with gradient norm statistics
    """
    total_norm = 0.0
    max_grad = 0.0
    min_grad = float('inf')
    param_count = 0
    
    for name, param in model.named_parameters():
        if param.grad is not None:
            param_norm = param.grad.data.norm(2)
            total_norm += param_norm.item() ** 2
            max_grad = max(max_grad, param_norm.item())
            min_grad = min(min_grad, param_norm.item())
            param_count += 1
            
            if verbose and param_norm.item() > max_norm:
                print(f"[WARNING] Large gradient in '{name}': {param_norm.item():.4f}")
    
    total_norm = total_norm ** (1. / 2)
    
    stats = {
        'total_norm': total_norm,
        'max_grad': max_grad,
        'min_grad': min_grad if min_grad != float('inf') else 0.0,
        'param_count': param_count
    }
    
    if verbose and total_norm > max_norm:
        print(f"[WARNING] Total gradient norm ({total_norm:.4f}) exceeds max_norm ({max_norm})")
    
    return stats


def validate_data_loader(
    loader: DataLoader,
    num_batches: int = 5,
    verbose: bool = True
) -> Dict[str, any]:
    """
    Validate data loader and check for issues.
    
    Args:
        loader: Data loader to validate
        num_batches: Number of batches to check
        verbose: Whether to print information
        
    Returns:
        Dictionary with validation results
    """
    issues = []
    batch_shapes = []
    
    try:
        for batch_idx, (lr_images, hr_images) in enumerate(loader):
            if batch_idx >= num_batches:
                break
            
            # Check shapes
            if lr_images.shape[0] == 0:
                issues.append(f"Batch {batch_idx}: Empty batch")
            
            if hr_images.shape[0] == 0:
                issues.append(f"Batch {batch_idx}: Empty HR batch")
            
            # Check value ranges
            if lr_images.min() < 0 or lr_images.max() > 1.1:
                issues.append(f"Batch {batch_idx}: LR values out of range [0, 1]")
            
            if hr_images.min() < 0 or hr_images.max() > 1.1:
                issues.append(f"Batch {batch_idx}: HR values out of range [0, 1]")
            
            # Check for NaN/Inf
            if torch.isnan(lr_images).any():
                issues.append(f"Batch {batch_idx}: NaN in LR images")
            
            if torch.isnan(hr_images).any():
                issues.append(f"Batch {batch_idx}: NaN in HR images")
            
            batch_shapes.append({
                'lr': list(lr_images.shape),
                'hr': list(hr_images.shape)
            })
        
        if verbose:
            if issues:
                print("[WARNING] Data loader issues found:")
                for issue in issues:
                    print(f"  - {issue}")
            else:
                print("[INFO] Data loader validation passed")
            
            print(f"[INFO] Batch shapes: {batch_shapes[:3]}...")
    
    except Exception as e:
        issues.append(f"Error during validation: {str(e)}")
        if verbose:
            print(f"[ERROR] Data loader validation failed: {e}")
    
    return {
        'valid': len(issues) == 0,
        'issues': issues,
        'batch_shapes': batch_shapes
    }


def check_model_outputs(
    model: nn.Module,
    sample_input: torch.Tensor,
    verbose: bool = True
) -> Dict[str, any]:
    """
    Check model outputs for issues.
    
    Args:
        model: PyTorch model
        sample_input: Sample input tensor
        verbose: Whether to print information
        
    Returns:
        Dictionary with output validation results
    """
    model.eval()
    issues = []
    
    with torch.no_grad():
        try:
            output = model(sample_input)
            
            # Check for NaN/Inf
            if torch.isnan(output).any():
                issues.append("NaN in model output")
            
            if torch.isinf(output).any():
                issues.append("Inf in model output")
            
            # Check value range
            if output.min() < -1.1 or output.max() > 1.1:
                issues.append(f"Output values out of expected range: [{output.min():.4f}, {output.max():.4f}]")
            
            # Check shape
            expected_shape = list(sample_input.shape)
            expected_shape[1] = output.shape[1]  # Channels might differ
            if list(output.shape) != expected_shape:
                issues.append(f"Unexpected output shape: {list(output.shape)} vs expected {expected_shape}")
            
            if verbose:
                if issues:
                    print("[WARNING] Model output issues:")
                    for issue in issues:
                        print(f"  - {issue}")
                else:
                    print(f"[INFO] Model output validation passed. Shape: {list(output.shape)}, Range: [{output.min():.4f}, {output.max():.4f}]")
        
        except Exception as e:
            issues.append(f"Error during forward pass: {str(e)}")
            if verbose:
                print(f"[ERROR] Model output check failed: {e}")
    
    return {
        'valid': len(issues) == 0,
        'issues': issues,
        'output_shape': list(output.shape) if 'output' in locals() else None
    }


def apply_gradient_clipping(
    model: nn.Module,
    max_norm: float = 1.0
) -> float:
    """
    Apply gradient clipping to model parameters.
    
    Args:
        model: PyTorch model
        max_norm: Maximum gradient norm
        
    Returns:
        Total gradient norm before clipping
    """
    total_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=max_norm)
    return total_norm.item()


def print_training_summary(
    epoch: int,
    losses: Dict[str, float],
    metrics: Optional[Dict[str, float]] = None
):
    """
    Print a formatted training summary.
    
    Args:
        epoch: Current epoch
        losses: Training losses
        metrics: Validation metrics (optional)
    """
    print(f"\n{'='*60}")
    print(f"Epoch {epoch} Summary")
    print(f"{'='*60}")
    print("Training Losses:")
    for key, value in losses.items():
        print(f"  {key}: {value:.6f}")
    
    if metrics:
        print("\nValidation Metrics:")
        for key, value in metrics.items():
            print(f"  {key}: {value:.6f}")
    print(f"{'='*60}\n")

