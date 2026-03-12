"""Utility for loading configuration from YAML files"""

import yaml
from pathlib import Path
from typing import Optional
from src.config import SystemConfig


def load_config(config_path: Optional[str] = None) -> SystemConfig:
    """
    Load configuration from YAML file or use defaults
    
    Args:
        config_path: Path to YAML configuration file. If None, uses default config.
        
    Returns:
        SystemConfig instance with loaded configuration
    """
    if config_path is None:
        config_path = "configs/default_config.yaml"
    
    config_file = Path(config_path)
    
    if not config_file.exists():
        print(f"Config file {config_path} not found. Using default configuration.")
        return SystemConfig()
    
    with open(config_file, 'r') as f:
        config_dict = yaml.safe_load(f)
    
    return SystemConfig(**config_dict)


def save_config(config: SystemConfig, output_path: str) -> None:
    """
    Save configuration to YAML file
    
    Args:
        config: SystemConfig instance to save
        output_path: Path where to save the configuration
    """
    config_dict = config.model_dump()
    
    output_file = Path(output_path)
    output_file.parent.mkdir(parents=True, exist_ok=True)
    
    with open(output_file, 'w') as f:
        yaml.dump(config_dict, f, default_flow_style=False, sort_keys=False)
