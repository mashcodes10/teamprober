"""
Configuration management for disaster response survivor detection.
"""

import yaml
import json
from pathlib import Path
from typing import Any, Dict, Optional, Union
from dataclasses import dataclass, field

from .logger import get_logger

logger = get_logger(__name__)


@dataclass
class Config:
    """
    Configuration class for the disaster response survivor detection system.
    """
    
    # Model configuration
    device: str = "cpu"
    model_path: Optional[str] = None
    damage_model_path: Optional[str] = None
    human_presence_model_path: Optional[str] = None
    
    # Image processing configuration
    preprocessing: Dict[str, Any] = field(default_factory=lambda: {
        'target_size': (512, 512),
        'normalize': True,
        'enhance_contrast': True,
        'remove_noise': True
    })
    
    # Analysis configuration
    heatmap_weights: Dict[str, float] = field(default_factory=lambda: {
        'damage': 0.3,
        'accessibility': 0.2,
        'human_presence': 0.4,
        'temporal': 0.1
    })
    
    # Damage assessment configuration
    damage_assessment: Dict[str, Any] = field(default_factory=lambda: {
        'confidence_threshold': 0.5,
        'damage_types': ['no_damage', 'minor_damage', 'moderate_damage', 'severe_damage', 'destroyed']
    })
    
    # Accessibility configuration
    accessibility: Dict[str, Any] = field(default_factory=lambda: {
        'road_width_threshold': 3.0,
        'obstacle_height_threshold': 2.0,
        'clearance_radius': 10,
        'threshold': 0.6
    })
    
    # Human presence detection configuration
    human_presence: Dict[str, Any] = field(default_factory=lambda: {
        'confidence_threshold': 0.5,
        'min_object_area': 10,
        'object_classes': ['background', 'person', 'vehicle']
    })
    
    # Temporal analysis configuration
    temporal: Dict[str, Any] = field(default_factory=lambda: {
        'time_decay_factor': 0.1,
        'urgency_threshold': 24,
        'coverage_history_path': 'coverage_history.json'
    })
    
    # Heatmap configuration
    heatmap_threshold: float = 0.1
    priority_threshold: float = 0.7
    
    # Real-time processing
    real_time: bool = False
    stream_buffer_size: int = 10
    
    # Output configuration
    output_format: str = "png"
    save_explainable_layers: bool = True
    output_quality: int = 95
    
    @classmethod
    def load(cls, config_path: Union[str, Path]) -> 'Config':
        """
        Load configuration from file.
        
        Args:
            config_path: Path to configuration file (YAML or JSON)
            
        Returns:
            Config instance
        """
        config_path = Path(config_path)
        logger.info(f"Loading configuration from {config_path}")
        
        if not config_path.exists():
            logger.warning(f"Configuration file {config_path} not found. Using default configuration.")
            return cls()
        
        try:
            with open(config_path, 'r') as f:
                if config_path.suffix.lower() in ['.yaml', '.yml']:
                    config_data = yaml.safe_load(f)
                elif config_path.suffix.lower() == '.json':
                    config_data = json.load(f)
                else:
                    raise ValueError(f"Unsupported configuration file format: {config_path.suffix}")
            
            # Create config instance with loaded data
            config = cls()
            config._update_from_dict(config_data)
            
            logger.info("Configuration loaded successfully")
            return config
            
        except Exception as e:
            logger.error(f"Failed to load configuration: {e}")
            logger.info("Using default configuration")
            return cls()
    
    def save(self, config_path: Union[str, Path]):
        """
        Save configuration to file.
        
        Args:
            config_path: Path to save configuration file
        """
        config_path = Path(config_path)
        logger.info(f"Saving configuration to {config_path}")
        
        try:
            config_data = self._to_dict()
            
            with open(config_path, 'w') as f:
                if config_path.suffix.lower() in ['.yaml', '.yml']:
                    yaml.dump(config_data, f, default_flow_style=False, indent=2)
                elif config_path.suffix.lower() == '.json':
                    json.dump(config_data, f, indent=2)
                else:
                    raise ValueError(f"Unsupported configuration file format: {config_path.suffix}")
            
            logger.info("Configuration saved successfully")
            
        except Exception as e:
            logger.error(f"Failed to save configuration: {e}")
    
    def get(self, key: str, default: Any = None) -> Any:
        """
        Get configuration value using dot notation.
        
        Args:
            key: Configuration key (e.g., 'preprocessing.target_size')
            default: Default value if key not found
            
        Returns:
            Configuration value
        """
        keys = key.split('.')
        value = self.__dict__
        
        try:
            for k in keys:
                value = value[k]
            return value
        except (KeyError, TypeError):
            return default
    
    def set(self, key: str, value: Any):
        """
        Set configuration value using dot notation.
        
        Args:
            key: Configuration key (e.g., 'preprocessing.target_size')
            value: Value to set
        """
        keys = key.split('.')
        config = self.__dict__
        
        # Navigate to the parent of the target key
        for k in keys[:-1]:
            if k not in config:
                config[k] = {}
            config = config[k]
        
        # Set the value
        config[keys[-1]] = value
    
    def _update_from_dict(self, data: Dict[str, Any]):
        """Update configuration from dictionary."""
        for key, value in data.items():
            if isinstance(value, dict) and hasattr(self, key):
                # Recursively update nested dictionaries
                current_value = getattr(self, key)
                if isinstance(current_value, dict):
                    current_value.update(value)
                else:
                    setattr(self, key, value)
            else:
                setattr(self, key, value)
    
    def _to_dict(self) -> Dict[str, Any]:
        """Convert configuration to dictionary."""
        result = {}
        for key, value in self.__dict__.items():
            if not key.startswith('_'):
                result[key] = value
        return result
    
    def validate(self) -> bool:
        """
        Validate configuration parameters.
        
        Returns:
            True if configuration is valid, False otherwise
        """
        errors = []
        
        # Validate device
        if self.device not in ['cpu', 'cuda', 'mps']:
            errors.append(f"Invalid device: {self.device}")
        
        # Validate heatmap weights sum to 1.0
        weight_sum = sum(self.heatmap_weights.values())
        if abs(weight_sum - 1.0) > 1e-6:
            errors.append(f"Heatmap weights must sum to 1.0, got {weight_sum}")
        
        # Validate thresholds are in [0, 1]
        for threshold_name in ['heatmap_threshold', 'priority_threshold']:
            threshold_value = getattr(self, threshold_name)
            if not 0 <= threshold_value <= 1:
                errors.append(f"{threshold_name} must be in [0, 1], got {threshold_value}")
        
        # Validate target size
        if 'target_size' in self.preprocessing:
            target_size = self.preprocessing['target_size']
            if not (isinstance(target_size, (list, tuple)) and len(target_size) == 2):
                errors.append("target_size must be a tuple of (height, width)")
            elif not all(isinstance(x, int) and x > 0 for x in target_size):
                errors.append("target_size values must be positive integers")
        
        if errors:
            logger.error("Configuration validation failed:")
            for error in errors:
                logger.error(f"  - {error}")
            return False
        
        logger.info("Configuration validation passed")
        return True
    
    def __str__(self) -> str:
        """String representation of configuration."""
        return f"Config(device={self.device}, real_time={self.real_time})"
    
    def __repr__(self) -> str:
        """Detailed string representation of configuration."""
        return f"Config({self._to_dict()})"
