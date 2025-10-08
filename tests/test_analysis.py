"""
Tests for analysis modules.
"""

import pytest
import numpy as np
from unittest.mock import Mock, patch

from prober.utils.config import Config
from prober.analysis.heatmap_generator import HeatmapGenerator
from prober.analysis.damage_assessor import DamageAssessor
from prober.analysis.accessibility_analyzer import AccessibilityAnalyzer
from prober.analysis.human_presence_detector import HumanPresenceDetector
from prober.analysis.temporal_analyzer import TemporalAnalyzer


class TestHeatmapGenerator:
    """Test cases for HeatmapGenerator."""
    
    def setup_method(self):
        """Set up test fixtures."""
        self.config = Config()
        self.heatmap_generator = HeatmapGenerator(self.config)
    
    def test_initialization(self):
        """Test HeatmapGenerator initialization."""
        assert self.heatmap_generator.config == self.config
        assert 'damage' in self.heatmap_generator.weights
        assert 'accessibility' in self.heatmap_generator.weights
        assert 'human_presence' in self.heatmap_generator.weights
        assert 'temporal' in self.heatmap_generator.weights
    
    def test_generate_heatmap(self):
        """Test heatmap generation."""
        # Create mock image
        image = np.random.rand(100, 100, 3).astype(np.float32)
        
        # Mock the analysis modules
        with patch.object(self.heatmap_generator.damage_assessor, 'analyze') as mock_damage, \
             patch.object(self.heatmap_generator.accessibility_analyzer, 'analyze') as mock_access, \
             patch.object(self.heatmap_generator.human_presence_detector, 'detect') as mock_human, \
             patch.object(self.heatmap_generator.temporal_analyzer, 'analyze') as mock_temporal:
            
            # Set up mock returns
            mock_damage.return_value = {
                'heatmap': np.random.rand(100, 100),
                'confidence': 0.8,
                'damage_types': ['moderate_damage']
            }
            mock_access.return_value = {
                'heatmap': np.random.rand(100, 100),
                'confidence': 0.7,
                'obstacles': []
            }
            mock_human.return_value = {
                'heatmap': np.random.rand(100, 100),
                'confidence': 0.9,
                'detected_objects': []
            }
            mock_temporal.return_value = {
                'heatmap': np.random.rand(100, 100),
                'confidence': 0.6,
                'time_since_coverage': 12.0
            }
            
            # Generate heatmap
            result = self.heatmap_generator.generate(image)
            
            # Verify result structure
            assert 'priority_heatmap' in result
            assert 'explainable_layers' in result
            assert 'high_priority_zones' in result
            assert 'metadata' in result
            
            # Verify heatmap shape
            assert result['priority_heatmap'].shape == (100, 100)
            
            # Verify explainable layers
            explainable_layers = result['explainable_layers']
            assert 'damage_layer' in explainable_layers
            assert 'accessibility_layer' in explainable_layers
            assert 'human_presence_layer' in explainable_layers
            assert 'temporal_layer' in explainable_layers


class TestDamageAssessor:
    """Test cases for DamageAssessor."""
    
    def setup_method(self):
        """Set up test fixtures."""
        self.config = Config()
        self.damage_assessor = DamageAssessor(self.config)
    
    def test_initialization(self):
        """Test DamageAssessor initialization."""
        assert self.damage_assessor.config == self.config
        assert len(self.damage_assessor.damage_classes) == 5
        assert len(self.damage_assessor.damage_weights) == 5
    
    def test_analyze_damage(self):
        """Test damage analysis."""
        # Create mock image
        image = np.random.rand(100, 100, 3).astype(np.float32)
        
        # Mock the model
        with patch.object(self.damage_assessor.model, 'eval'), \
             patch.object(self.damage_assessor.model, '__call__') as mock_forward:
            
            # Mock model output
            mock_output = Mock()
            mock_output.cpu.return_value.numpy.return_value = [
                np.random.rand(5, 100, 100)  # 5 damage classes
            ]
            mock_forward.return_value = mock_output
            
            # Analyze damage
            result = self.damage_assessor.analyze(image)
            
            # Verify result structure
            assert 'heatmap' in result
            assert 'damage_map' in result
            assert 'damage_probs' in result
            assert 'confidence' in result
            assert 'damage_stats' in result
            assert 'damaged_buildings' in result
            assert 'damage_types' in result
            
            # Verify shapes
            assert result['heatmap'].shape == (100, 100)
            assert result['damage_map'].shape == (100, 100)
            assert result['damage_probs'].shape == (5, 100, 100)


class TestAccessibilityAnalyzer:
    """Test cases for AccessibilityAnalyzer."""
    
    def setup_method(self):
        """Set up test fixtures."""
        self.config = Config()
        self.accessibility_analyzer = AccessibilityAnalyzer(self.config)
    
    def test_initialization(self):
        """Test AccessibilityAnalyzer initialization."""
        assert self.accessibility_analyzer.config == self.config
        assert 'road_access' in self.accessibility_analyzer.accessibility_weights
        assert 'obstacle_density' in self.accessibility_analyzer.accessibility_weights
    
    def test_analyze_accessibility(self):
        """Test accessibility analysis."""
        # Create mock image
        image = np.random.rand(100, 100, 3).astype(np.uint8)
        
        # Analyze accessibility
        result = self.accessibility_analyzer.analyze(image)
        
        # Verify result structure
        assert 'heatmap' in result
        assert 'road_access' in result
        assert 'obstacle_density' in result
        assert 'terrain_roughness' in result
        assert 'water_barriers' in result
        assert 'accessible_zones' in result
        assert 'confidence' in result
        assert 'obstacles' in result
        
        # Verify shapes
        assert result['heatmap'].shape == (100, 100)
        assert result['road_access'].shape == (100, 100)
        assert result['obstacle_density'].shape == (100, 100)


class TestHumanPresenceDetector:
    """Test cases for HumanPresenceDetector."""
    
    def setup_method(self):
        """Set up test fixtures."""
        self.config = Config()
        self.human_presence_detector = HumanPresenceDetector(self.config)
    
    def test_initialization(self):
        """Test HumanPresenceDetector initialization."""
        assert self.human_presence_detector.config == self.config
        assert len(self.human_presence_detector.object_classes) == 3
        assert len(self.human_presence_detector.presence_indicators) == 3
    
    def test_detect_human_presence(self):
        """Test human presence detection."""
        # Create mock image
        image = np.random.rand(100, 100, 3).astype(np.float32)
        
        # Mock the model
        with patch.object(self.human_presence_detector.model, 'eval'), \
             patch.object(self.human_presence_detector.model, '__call__') as mock_forward:
            
            # Mock model output
            detection_output = Mock()
            detection_output.cpu.return_value.numpy.return_value = [
                np.random.rand(3)  # 3 classes
            ]
            segmentation_output = Mock()
            segmentation_output.cpu.return_value.numpy.return_value = [
                np.random.rand(3, 100, 100)  # 3 classes, 100x100
            ]
            mock_forward.return_value = (detection_output, segmentation_output)
            
            # Detect human presence
            result = self.human_presence_detector.detect(image)
            
            # Verify result structure
            assert 'heatmap' in result
            assert 'segmentation_map' in result
            assert 'segmentation_probs' in result
            assert 'detected_objects' in result
            assert 'confidence' in result
            assert 'activity_patterns' in result
            assert 'presence_score' in result
            
            # Verify shapes
            assert result['heatmap'].shape == (100, 100)
            assert result['segmentation_map'].shape == (100, 100)
            assert result['segmentation_probs'].shape == (3, 100, 100)


class TestTemporalAnalyzer:
    """Test cases for TemporalAnalyzer."""
    
    def setup_method(self):
        """Set up test fixtures."""
        self.config = Config()
        self.temporal_analyzer = TemporalAnalyzer(self.config)
    
    def test_initialization(self):
        """Test TemporalAnalyzer initialization."""
        assert self.temporal_analyzer.config == self.config
        assert self.temporal_analyzer.time_decay_factor == 0.1
        assert self.temporal_analyzer.urgency_threshold == 24
    
    def test_analyze_temporal(self):
        """Test temporal analysis."""
        # Create mock image
        image = np.random.rand(100, 100, 3).astype(np.uint8)
        
        # Mock metadata
        metadata = {
            'timestamp': '2024-01-01T12:00:00',
            'location': 'test_location'
        }
        
        # Analyze temporal factors
        result = self.temporal_analyzer.analyze(image, metadata)
        
        # Verify result structure
        assert 'heatmap' in result
        assert 'time_since_coverage' in result
        assert 'urgency_score' in result
        assert 'temporal_patterns' in result
        assert 'confidence' in result
        assert 'coverage_frequency' in result
        
        # Verify shapes
        assert result['heatmap'].shape == (100, 100)
        
        # Verify time calculations
        assert isinstance(result['time_since_coverage'], float)
        assert isinstance(result['urgency_score'], float)
        assert 0 <= result['urgency_score'] <= 1
