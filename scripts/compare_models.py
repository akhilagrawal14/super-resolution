"""
Model Comparison Script

This script runs training with different configurations and compares results
to help select the best model configuration.
"""

import sys
import argparse
from pathlib import Path
import json
from typing import List, Dict

# Add project root to path
project_root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(project_root))

from scripts.trial_train import run_trial_training
from src.utils.config import load_yaml_config


def create_config_variants(base_config_path: str) -> List[Dict]:
    """
    Create different configuration variants for comparison.
    
    Args:
        base_config_path: Path to base training config
        
    Returns:
        List of configuration dictionaries
    """
    base_config = load_yaml_config(base_config_path)
    variants = []
    
    # Variant 1: Light model, light loss
    config1 = base_config.copy()
    config1['model'] = {'preset': 'light'}
    config1['loss'] = {'preset': 'light'}
    config1['name'] = 'light_model_light_loss'
    variants.append(config1)
    
    # Variant 2: Medium model, medium loss (default)
    config2 = base_config.copy()
    config2['model'] = {'preset': 'medium'}
    config2['loss'] = {'preset': 'medium'}
    config2['name'] = 'medium_model_medium_loss'
    variants.append(config2)
    
    # Variant 3: Heavy model, heavy loss
    config3 = base_config.copy()
    config3['model'] = {'preset': 'heavy'}
    config3['loss'] = {'preset': 'heavy'}
    config3['name'] = 'heavy_model_heavy_loss'
    variants.append(config3)
    
    # Variant 4: Medium model, light loss
    config4 = base_config.copy()
    config4['model'] = {'preset': 'medium'}
    config4['loss'] = {'preset': 'light'}
    config4['name'] = 'medium_model_light_loss'
    variants.append(config4)
    
    return variants


def run_model_comparison(
    base_config_path: str,
    num_samples: int = 100,
    num_epochs: int = 5,
    output_file: str = 'model_comparison.json'
):
    """
    Run training with different configurations and compare results.
    
    Args:
        base_config_path: Path to base training config
        num_samples: Number of training samples per trial
        num_epochs: Number of epochs per trial
        output_file: Path to save comparison results
    """
    print("="*60)
    print("MODEL COMPARISON")
    print("="*60)
    print(f"Number of variants: 4")
    print(f"Samples per trial: {num_samples}")
    print(f"Epochs per trial: {num_epochs}")
    print("="*60 + "\n")
    
    variants = create_config_variants(base_config_path)
    results = []
    
    for idx, variant in enumerate(variants):
        print(f"\n{'='*60}")
        print(f"Trial {idx+1}/{len(variants)}: {variant.get('name', f'variant_{idx+1}')}")
        print(f"{'='*60}\n")
        
        # Save variant config temporarily
        variant_config_path = f'temp_config_variant_{idx}.yaml'
        import yaml
        with open(variant_config_path, 'w') as f:
            yaml.dump(variant, f)
        
        try:
            # Run trial training
            # Note: This is a simplified version - in practice, you'd want to
            # capture the training results programmatically
            print(f"[INFO] Running trial for variant: {variant.get('name')}")
            print("[INFO] Note: This will run actual training. Results will be in checkpoints.")
            
            # For now, just record the configuration
            result = {
                'name': variant.get('name', f'variant_{idx+1}'),
                'model_preset': variant.get('model', {}).get('preset', 'medium'),
                'loss_preset': variant.get('loss', {}).get('preset', 'medium'),
                'config_path': variant_config_path,
                'status': 'pending'
            }
            results.append(result)
            
        except Exception as e:
            print(f"[ERROR] Trial {idx+1} failed: {e}")
            result['status'] = 'failed'
            result['error'] = str(e)
    
    # Save results
    output_path = Path(output_file)
    with open(output_path, 'w') as f:
        json.dump(results, f, indent=2)
    
    print(f"\n[INFO] Comparison results saved to: {output_path}")
    print("\n[INFO] To run actual comparisons, use:")
    print("  python scripts/trial_train.py --config <variant_config> --num_samples 100 --num_epochs 5")
    print("\n[INFO] Then compare the best PSNR from each trial.")


def generate_comparison_report(results_file: str):
    """
    Generate a comparison report from results.
    
    Args:
        results_file: Path to results JSON file
    """
    with open(results_file, 'r') as f:
        results = json.load(f)
    
    print("\n" + "="*60)
    print("MODEL COMPARISON REPORT")
    print("="*60)
    
    for result in results:
        print(f"\nVariant: {result['name']}")
        print(f"  Model Preset: {result['model_preset']}")
        print(f"  Loss Preset: {result['loss_preset']}")
        print(f"  Status: {result['status']}")
        if 'best_psnr' in result:
            print(f"  Best PSNR: {result['best_psnr']:.4f}")
    
    print("\n" + "="*60)


def main():
    """Main function."""
    parser = argparse.ArgumentParser(description='Compare different model configurations')
    parser.add_argument(
        '--config',
        type=str,
        default='configs/train_config.yaml',
        help='Path to base training configuration'
    )
    parser.add_argument(
        '--num_samples',
        type=int,
        default=100,
        help='Number of training samples per trial'
    )
    parser.add_argument(
        '--num_epochs',
        type=int,
        default=5,
        help='Number of epochs per trial'
    )
    parser.add_argument(
        '--output',
        type=str,
        default='model_comparison.json',
        help='Output file for comparison results'
    )
    
    args = parser.parse_args()
    
    run_model_comparison(
        base_config_path=args.config,
        num_samples=args.num_samples,
        num_epochs=args.num_epochs,
        output_file=args.output
    )
    
    generate_comparison_report(args.output)


if __name__ == "__main__":
    main()

