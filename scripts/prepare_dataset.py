"""
Dataset Preparation and Validation Script

This script validates the dataset and generates statistics.
Since we're using on-the-fly LR generation, we only need to validate HR images.
"""

import os
from pathlib import Path
from PIL import Image
import numpy as np
from tqdm import tqdm
from collections import defaultdict
import argparse
from typing import Tuple, Optional


def validate_image(image_path: Path) -> Tuple[bool, Optional[str], Optional[dict]]:
    """
    Validate a single image file.
    
    Args:
        image_path: Path to image file
        
    Returns:
        Tuple of (is_valid, error_message, image_info)
        image_info: dict with 'width', 'height', 'channels', 'format', 'size_bytes'
    """
    try:
        with Image.open(image_path) as img:
            # Verify image can be loaded
            img.verify()
        
        # Reopen to get info (verify() closes the image)
        with Image.open(image_path) as img:
            img_array = np.array(img)
            
            info = {
                'width': img.width,
                'height': img.height,
                'channels': img_array.shape[2] if len(img_array.shape) == 3 else 1,
                'format': img.format,
                'size_bytes': image_path.stat().st_size
            }
        
        return True, None, info
        
    except Exception as e:
        return False, str(e), None


def validate_dataset(hr_dir: Path, image_extensions: tuple = ('.png', '.jpg', '.jpeg', '.PNG', '.JPG', '.JPEG')) -> dict:
    """
    Validate all images in dataset directory.
    
    Args:
        hr_dir: Directory containing HR images
        image_extensions: Tuple of valid image extensions
        
    Returns:
        Dictionary with validation results
    """
    hr_dir = Path(hr_dir)
    
    if not hr_dir.exists():
        raise ValueError(f"Directory {hr_dir} does not exist")
    
    # Find all image files
    image_paths = []
    for ext in image_extensions:
        image_paths.extend(list(hr_dir.glob(f'*{ext}')))
    
    image_paths = sorted(image_paths)
    
    print(f"[INFO] Found {len(image_paths)} images in {hr_dir}")
    
    # Validate each image
    valid_count = 0
    invalid_count = 0
    errors = []
    image_info_list = []
    
    for img_path in tqdm(image_paths, desc="Validating images"):
        is_valid, error_msg, info = validate_image(img_path)
        
        if is_valid:
            valid_count += 1
            image_info_list.append(info)
        else:
            invalid_count += 1
            errors.append({
                'path': str(img_path),
                'error': error_msg
            })
    
    return {
        'total_images': len(image_paths),
        'valid_images': valid_count,
        'invalid_images': invalid_count,
        'errors': errors,
        'image_info': image_info_list
    }


def generate_statistics(validation_results: dict) -> dict:
    """
    Generate statistics from validation results.
    
    Args:
        validation_results: Results from validate_dataset()
        
    Returns:
        Dictionary with statistics
    """
    if not validation_results['image_info']:
        return {}
    
    info_list = validation_results['image_info']
    
    # Image dimensions
    widths = [info['width'] for info in info_list]
    heights = [info['height'] for info in info_list]
    channels = [info['channels'] for info in info_list]
    sizes = [info['size_bytes'] for info in info_list]
    
    # Format distribution
    formats = defaultdict(int)
    for info in info_list:
        formats[info['format']] += 1
    
    stats = {
        'total_images': validation_results['total_images'],
        'valid_images': validation_results['valid_images'],
        'invalid_images': validation_results['invalid_images'],
        
        'dimensions': {
            'width': {
                'min': min(widths),
                'max': max(widths),
                'mean': np.mean(widths),
                'median': np.median(widths),
                'std': np.std(widths)
            },
            'height': {
                'min': min(heights),
                'max': max(heights),
                'mean': np.mean(heights),
                'median': np.median(heights),
                'std': np.std(heights)
            }
        },
        
        'channels': {
            'unique': list(set(channels)),
            'distribution': {ch: channels.count(ch) for ch in set(channels)}
        },
        
        'file_sizes': {
            'min_bytes': min(sizes),
            'max_bytes': max(sizes),
            'mean_bytes': np.mean(sizes),
            'median_bytes': np.median(sizes),
            'total_bytes': sum(sizes),
            'total_gb': sum(sizes) / (1024 ** 3)
        },
        
        'formats': dict(formats)
    }
    
    return stats


def print_statistics(stats: dict):
    """
    Print statistics in a readable format.
    
    Args:
        stats: Statistics dictionary
    """
    print("\n" + "="*60)
    print("DATASET STATISTICS")
    print("="*60)
    
    print(f"\nTotal Images: {stats['total_images']}")
    print(f"Valid Images: {stats['valid_images']}")
    print(f"Invalid Images: {stats['invalid_images']}")
    
    if stats['invalid_images'] > 0:
        print("\n⚠️  WARNING: Some images failed validation!")
    
    print("\n--- Image Dimensions ---")
    dims = stats['dimensions']
    print(f"Width:  {dims['width']['min']} - {dims['width']['max']} "
          f"(mean: {dims['width']['mean']:.1f}, median: {dims['width']['median']:.1f})")
    print(f"Height: {dims['height']['min']} - {dims['height']['max']} "
          f"(mean: {dims['height']['mean']:.1f}, median: {dims['height']['median']:.1f})")
    
    print("\n--- Channels ---")
    for ch, count in stats['channels']['distribution'].items():
        print(f"{ch} channels: {count} images")
    
    print("\n--- File Sizes ---")
    sizes = stats['file_sizes']
    print(f"Total Size: {sizes['total_gb']:.2f} GB")
    print(f"Mean Size: {sizes['mean_bytes'] / (1024**2):.2f} MB")
    print(f"Size Range: {sizes['min_bytes'] / (1024**2):.2f} MB - "
          f"{sizes['max_bytes'] / (1024**2):.2f} MB")
    
    print("\n--- Image Formats ---")
    for fmt, count in stats['formats'].items():
        print(f"{fmt}: {count} images")
    
    print("="*60 + "\n")


def main():
    parser = argparse.ArgumentParser(description='Validate and analyze dataset')
    parser.add_argument(
        '--hr_dir',
        type=str,
        required=True,
        help='Directory containing HR images'
    )
    parser.add_argument(
        '--output',
        type=str,
        default=None,
        help='Output file to save statistics (JSON format)'
    )
    
    args = parser.parse_args()
    
    hr_dir = Path(args.hr_dir)
    
    print(f"[INFO] Validating dataset in {hr_dir}")
    
    # Validate dataset
    validation_results = validate_dataset(hr_dir)
    
    # Generate statistics
    stats = generate_statistics(validation_results)
    
    # Print statistics
    print_statistics(stats)
    
    # Save to file if requested
    if args.output:
        import json
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(output_path, 'w') as f:
            json.dump(stats, f, indent=2)
        
        print(f"[INFO] Statistics saved to {output_path}")
    
    # Exit with error if invalid images found
    if validation_results['invalid_images'] > 0:
        print(f"[ERROR] Found {validation_results['invalid_images']} invalid images!")
        for error in validation_results['errors'][:10]:  # Show first 10 errors
            print(f"  - {error['path']}: {error['error']}")
        if len(validation_results['errors']) > 10:
            print(f"  ... and {len(validation_results['errors']) - 10} more")
        exit(1)
    
    print("[SUCCESS] All images validated successfully!")


if __name__ == "__main__":
    main()
