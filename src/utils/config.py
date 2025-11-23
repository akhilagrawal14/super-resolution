"""
Configuration Management Utilities

This module provides utilities for loading and managing configuration files.
"""

import yaml
from pathlib import Path
from typing import Dict, Any, Optional, Union


def load_yaml_config(config_path: Union[str, Path]) -> Dict[str, Any]:
    """
    Load configuration from YAML file.
    
    Args:
        config_path: Path to YAML configuration file
        
    Returns:
        Dictionary with configuration
    """
    config_path = Path(config_path)
    
    if not config_path.exists():
        raise FileNotFoundError(f"Configuration file not found: {config_path}")
    
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    return config


def get_degradation_config(
    config_path: Optional[Union[str, Path]] = None,
    preset: Optional[str] = None
) -> Dict[str, Any]:
    """
    Load degradation configuration from YAML file.
    
    Args:
        config_path: Path to degradation config YAML. If None, uses default.
        preset: Preset name to use ('light', 'medium', 'heavy'). If None, uses base config.
        
    Returns:
        Degradation configuration dictionary
    """
    if config_path is None:
        # Use default config path
        project_root = Path(__file__).resolve().parents[2]
        config_path = project_root / "configs" / "degradation_config.yaml"
    
    config = load_yaml_config(config_path)
    
    # Apply preset if specified
    if preset and 'presets' in config:
        if preset in config['presets']:
            preset_config = config['presets'][preset]
            # Merge preset with base config
            for key, value in preset_config.items():
                if key in config:
                    config[key].update(value)
                else:
                    config[key] = value
        else:
            print(f"[WARNING] Preset '{preset}' not found. Using base config.")
    
    return config


def get_augmentation_config(
    config_path: Optional[Union[str, Path]] = None,
    preset: Optional[str] = None
) -> Dict[str, Any]:
    """
    Load augmentation configuration from YAML file.
    
    Args:
        config_path: Path to augmentation config YAML. If None, uses default.
        preset: Preset name to use ('light', 'medium', 'heavy'). If None, uses base config.
        
    Returns:
        Augmentation configuration dictionary
    """
    if config_path is None:
        # Use default config path
        project_root = Path(__file__).resolve().parents[2]
        config_path = project_root / "configs" / "augmentation_config.yaml"
    
    config = load_yaml_config(config_path)
    
    # Apply preset if specified
    if preset and 'presets' in config:
        if preset in config['presets']:
            preset_config = config['presets'][preset]
            # Merge preset with base config
            for key, value in preset_config.items():
                if key in config:
                    config[key].update(value)
                else:
                    config[key] = value
        else:
            print(f"[WARNING] Preset '{preset}' not found. Using base config.")
    
    return config


def get_model_config(
    config_path: Optional[Union[str, Path]] = None,
    preset: Optional[str] = None
) -> Dict[str, Any]:
    """
    Load model configuration from YAML file.
    
    Args:
        config_path: Path to model config YAML. If None, uses default.
        preset: Preset name to use ('light', 'medium', 'heavy'). If None, uses base config.
        
    Returns:
        Model configuration dictionary
    """
    if config_path is None:
        # Use default config path
        project_root = Path(__file__).resolve().parents[2]
        config_path = project_root / "configs" / "model_config.yaml"
    
    config = load_yaml_config(config_path)
    
    # Apply preset if specified
    if preset and 'presets' in config:
        if preset in config['presets']:
            preset_config = config['presets'][preset]
            # Merge preset with base config
            for key, value in preset_config.items():
                if key in config:
                    config[key].update(value)
                else:
                    config[key] = value
        else:
            print(f"[WARNING] Preset '{preset}' not found. Using base config.")
    
    return config


def get_loss_config(
    config_path: Optional[Union[str, Path]] = None,
    preset: Optional[str] = None
) -> Dict[str, Any]:
    """
    Load loss configuration from YAML file.
    
    Args:
        config_path: Path to loss config YAML. If None, uses default.
        preset: Preset name to use ('light', 'medium', 'heavy'). If None, uses base config.
        
    Returns:
        Loss configuration dictionary
    """
    if config_path is None:
        # Use default config path
        project_root = Path(__file__).resolve().parents[2]
        config_path = project_root / "configs" / "loss_config.yaml"
    
    config = load_yaml_config(config_path)
    
    # Apply preset if specified
    if preset and 'presets' in config:
        if preset in config['presets']:
            preset_config = config['presets'][preset]
            # Merge preset with base config
            for key, value in preset_config.items():
                if key in config.get('losses', {}):
                    config['losses'][key].update(value)
                else:
                    if 'losses' not in config:
                        config['losses'] = {}
                    config['losses'][key] = value
        else:
            print(f"[WARNING] Preset '{preset}' not found. Using base config.")
    
    return config


def get_train_config(
    config_path: Optional[Union[str, Path]] = None
) -> Dict[str, Any]:
    """
    Load training configuration from YAML file.
    
    Args:
        config_path: Path to training config YAML. If None, uses default.
        
    Returns:
        Training configuration dictionary
    """
    if config_path is None:
        # Use default config path
        project_root = Path(__file__).resolve().parents[2]
        config_path = project_root / "configs" / "train_config.yaml"
    
    config = load_yaml_config(config_path)
    return config

