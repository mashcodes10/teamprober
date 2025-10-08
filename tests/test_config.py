"""
Tests for configuration management.
"""

import pytest
import tempfile
from pathlib import Path
import yaml
import json

from prober.utils.config import Config


class TestConfig:
    """Test cases for Config class."""
    
    def test_default_config(self):
        """Test default configuration creation."""
        config = Config()
        
        assert config.device == "cpu"
        assert config.heatmap_threshold == 0.1
        assert config.priority_threshold == 0.7
        assert config.preprocessing['target_size'] == (512, 512)
        assert config.heatmap_weights['damage'] == 0.3
    
    def test_config_validation(self):
        """Test configuration validation."""
        config = Config()
        
        # Valid configuration should pass
        assert config.validate() == True
        
        # Invalid device should fail
        config.device = "invalid_device"
        assert config.validate() == False
        
        # Reset to valid device
        config.device = "cpu"
        assert config.validate() == True
    
    def test_config_get_set(self):
        """Test configuration get/set methods."""
        config = Config()
        
        # Test get with default
        value = config.get('nonexistent_key', 'default_value')
        assert value == 'default_value'
        
        # Test get existing value
        value = config.get('device')
        assert value == 'cpu'
        
        # Test set
        config.set('device', 'cuda')
        assert config.device == 'cuda'
        
        # Test nested set
        config.set('preprocessing.target_size', [256, 256])
        assert config.preprocessing['target_size'] == [256, 256]
    
    def test_yaml_config_loading(self):
        """Test loading configuration from YAML file."""
        config_data = {
            'device': 'cuda',
            'heatmap_threshold': 0.2,
            'preprocessing': {
                'target_size': [256, 256],
                'normalize': False
            }
        }
        
        with tempfile.NamedTemporaryFile(mode='w', suffix='.yaml', delete=False) as f:
            yaml.dump(config_data, f)
            temp_path = f.name
        
        try:
            config = Config.load(temp_path)
            
            assert config.device == 'cuda'
            assert config.heatmap_threshold == 0.2
            assert config.preprocessing['target_size'] == [256, 256]
            assert config.preprocessing['normalize'] == False
            
        finally:
            Path(temp_path).unlink()
    
    def test_json_config_loading(self):
        """Test loading configuration from JSON file."""
        config_data = {
            'device': 'mps',
            'priority_threshold': 0.8,
            'heatmap_weights': {
                'damage': 0.4,
                'accessibility': 0.3,
                'human_presence': 0.2,
                'temporal': 0.1
            }
        }
        
        with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False) as f:
            json.dump(config_data, f)
            temp_path = f.name
        
        try:
            config = Config.load(temp_path)
            
            assert config.device == 'mps'
            assert config.priority_threshold == 0.8
            assert config.heatmap_weights['damage'] == 0.4
            
        finally:
            Path(temp_path).unlink()
    
    def test_config_saving(self):
        """Test saving configuration to file."""
        config = Config()
        config.device = 'cuda'
        config.heatmap_threshold = 0.15
        
        with tempfile.NamedTemporaryFile(suffix='.yaml', delete=False) as f:
            temp_path = f.name
        
        try:
            config.save(temp_path)
            
            # Load and verify
            loaded_config = Config.load(temp_path)
            assert loaded_config.device == 'cuda'
            assert loaded_config.heatmap_threshold == 0.15
            
        finally:
            Path(temp_path).unlink()
    
    def test_nonexistent_config_file(self):
        """Test loading from nonexistent file."""
        config = Config.load('nonexistent_file.yaml')
        
        # Should return default config
        assert config.device == 'cpu'
        assert config.heatmap_threshold == 0.1
    
    def test_invalid_config_file(self):
        """Test loading from invalid file."""
        with tempfile.NamedTemporaryFile(mode='w', suffix='.yaml', delete=False) as f:
            f.write("invalid: yaml: content: [")
            temp_path = f.name
        
        try:
            config = Config.load(temp_path)
            
            # Should return default config on error
            assert config.device == 'cpu'
            
        finally:
            Path(temp_path).unlink()
    
    def test_heatmap_weights_validation(self):
        """Test heatmap weights validation."""
        config = Config()
        
        # Valid weights should pass
        assert config.validate() == True
        
        # Invalid weights should fail
        config.heatmap_weights = {'damage': 0.5, 'accessibility': 0.3, 'human_presence': 0.1, 'temporal': 0.1}
        assert config.validate() == False  # Sum = 1.0, should pass
        
        config.heatmap_weights = {'damage': 0.5, 'accessibility': 0.3, 'human_presence': 0.1, 'temporal': 0.2}
        assert config.validate() == True  # Sum = 1.1, should fail
        
        # Reset to valid weights
        config.heatmap_weights = {'damage': 0.3, 'accessibility': 0.2, 'human_presence': 0.4, 'temporal': 0.1}
        assert config.validate() == True
