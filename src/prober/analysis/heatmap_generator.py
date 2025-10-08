"""
Heatmap generation module for survivor zone prioritization.
"""

import numpy as np
import torch
from typing import Dict, Any, Optional, Tuple
from pathlib import Path

from ..utils.config import Config
from ..utils.logger import get_logger
from .damage_assessor import DamageAssessor
from .accessibility_analyzer import AccessibilityAnalyzer
from .human_presence_detector import HumanPresenceDetector
from .temporal_analyzer import TemporalAnalyzer

logger = get_logger(__name__)


class HeatmapGenerator:
    """
    Generates priority heatmaps by combining multiple analysis layers.
    """
    
    def __init__(self, config: Config):
        self.config = config
        self.device = torch.device(config.device)
        
        # Initialize analysis modules
        self.damage_assessor = DamageAssessor(config)
        self.accessibility_analyzer = AccessibilityAnalyzer(config)
        self.human_presence_detector = HumanPresenceDetector(config)
        self.temporal_analyzer = TemporalAnalyzer(config)
        
        # Weights for combining different factors
        self.weights = {
            'damage': config.get('heatmap_weights.damage', 0.3),
            'accessibility': config.get('heatmap_weights.accessibility', 0.2),
            'human_presence': config.get('heatmap_weights.human_presence', 0.4),
            'temporal': config.get('heatmap_weights.temporal', 0.1),
        }
        
        logger.info(f"HeatmapGenerator initialized with weights: {self.weights}")
    
    def generate(self, image: np.ndarray, metadata: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """
        Generate priority heatmap for survivor zones.
        
        Args:
            image: Input aerial image (H, W, C)
            metadata: Optional metadata including timestamp, location, etc.
            
        Returns:
            Dictionary containing heatmap data and explainable layers
        """
        logger.info(f"Generating heatmap for image shape: {image.shape}")
        
        # Run all analysis modules
        damage_analysis = self.damage_assessor.analyze(image)
        accessibility_analysis = self.accessibility_analyzer.analyze(image)
        human_presence_analysis = self.human_presence_detector.detect(image)
        temporal_analysis = self.temporal_analyzer.analyze(image, metadata)
        
        # Combine analyses into priority heatmap
        priority_heatmap = self._combine_analyses(
            damage_analysis,
            accessibility_analysis, 
            human_presence_analysis,
            temporal_analysis
        )
        
        # Generate explainable layers
        explainable_layers = self._create_explainable_layers(
            damage_analysis,
            accessibility_analysis,
            human_presence_analysis,
            temporal_analysis
        )
        
        # Find high-priority zones
        high_priority_zones = self._find_high_priority_zones(priority_heatmap)
        
        result = {
            'priority_heatmap': priority_heatmap,
            'explainable_layers': explainable_layers,
            'high_priority_zones': high_priority_zones,
            'metadata': {
                'image_shape': image.shape,
                'analysis_weights': self.weights,
                'timestamp': metadata.get('timestamp') if metadata else None,
            }
        }
        
        logger.info(f"Generated heatmap with {len(high_priority_zones)} high-priority zones")
        return result
    
    def _combine_analyses(self, damage_analysis: Dict, accessibility_analysis: Dict,
                         human_presence_analysis: Dict, temporal_analysis: Dict) -> np.ndarray:
        """Combine different analysis results into a single priority heatmap."""
        
        # Extract heatmaps from each analysis
        damage_heatmap = damage_analysis['heatmap']
        accessibility_heatmap = accessibility_analysis['heatmap']
        human_presence_heatmap = human_presence_analysis['heatmap']
        temporal_heatmap = temporal_analysis['heatmap']
        
        # Ensure all heatmaps have the same shape
        target_shape = damage_heatmap.shape
        accessibility_heatmap = self._resize_heatmap(accessibility_heatmap, target_shape)
        human_presence_heatmap = self._resize_heatmap(human_presence_heatmap, target_shape)
        temporal_heatmap = self._resize_heatmap(temporal_heatmap, target_shape)
        
        # Normalize heatmaps to [0, 1] range
        damage_heatmap = self._normalize_heatmap(damage_heatmap)
        accessibility_heatmap = self._normalize_heatmap(accessibility_heatmap)
        human_presence_heatmap = self._normalize_heatmap(human_presence_heatmap)
        temporal_heatmap = self._normalize_heatmap(temporal_heatmap)
        
        # Weighted combination
        priority_heatmap = (
            self.weights['damage'] * damage_heatmap +
            self.weights['accessibility'] * accessibility_heatmap +
            self.weights['human_presence'] * human_presence_heatmap +
            self.weights['temporal'] * temporal_heatmap
        )
        
        # Apply smoothing and post-processing
        priority_heatmap = self._post_process_heatmap(priority_heatmap)
        
        return priority_heatmap
    
    def _resize_heatmap(self, heatmap: np.ndarray, target_shape: Tuple[int, int]) -> np.ndarray:
        """Resize heatmap to target shape."""
        if heatmap.shape == target_shape:
            return heatmap
        
        from scipy.ndimage import zoom
        zoom_factors = (target_shape[0] / heatmap.shape[0], 
                       target_shape[1] / heatmap.shape[1])
        return zoom(heatmap, zoom_factors, order=1)
    
    def _normalize_heatmap(self, heatmap: np.ndarray) -> np.ndarray:
        """Normalize heatmap to [0, 1] range."""
        if heatmap.max() == heatmap.min():
            return np.zeros_like(heatmap)
        
        return (heatmap - heatmap.min()) / (heatmap.max() - heatmap.min())
    
    def _post_process_heatmap(self, heatmap: np.ndarray) -> np.ndarray:
        """Apply post-processing to the heatmap."""
        # Apply Gaussian smoothing
        from scipy.ndimage import gaussian_filter
        heatmap = gaussian_filter(heatmap, sigma=1.0)
        
        # Apply threshold to remove very low values
        threshold = self.config.get('heatmap_threshold', 0.1)
        heatmap[heatmap < threshold] = 0
        
        return heatmap
    
    def _create_explainable_layers(self, damage_analysis: Dict, accessibility_analysis: Dict,
                                  human_presence_analysis: Dict, temporal_analysis: Dict) -> Dict[str, Any]:
        """Create explainable layers for visualization."""
        return {
            'damage_layer': {
                'heatmap': damage_analysis['heatmap'],
                'confidence': damage_analysis['confidence'],
                'damage_types': damage_analysis.get('damage_types', []),
            },
            'accessibility_layer': {
                'heatmap': accessibility_analysis['heatmap'],
                'confidence': accessibility_analysis['confidence'],
                'obstacles': accessibility_analysis.get('obstacles', []),
            },
            'human_presence_layer': {
                'heatmap': human_presence_analysis['heatmap'],
                'confidence': human_presence_analysis['confidence'],
                'detected_objects': human_presence_analysis.get('detected_objects', []),
            },
            'temporal_layer': {
                'heatmap': temporal_analysis['heatmap'],
                'confidence': temporal_analysis['confidence'],
                'time_since_coverage': temporal_analysis.get('time_since_coverage', None),
            }
        }
    
    def _find_high_priority_zones(self, heatmap: np.ndarray) -> list:
        """Find high-priority zones in the heatmap."""
        from scipy.ndimage import label, center_of_mass
        
        # Threshold the heatmap
        threshold = self.config.get('priority_threshold', 0.7)
        binary_map = heatmap > threshold
        
        # Find connected components
        labeled_array, num_features = label(binary_map)
        
        high_priority_zones = []
        for i in range(1, num_features + 1):
            # Get coordinates of this component
            coords = np.where(labeled_array == i)
            if len(coords[0]) == 0:
                continue
                
            # Calculate center of mass
            center = center_of_mass(labeled_array == i)
            
            # Calculate priority score (average heatmap value in this zone)
            zone_values = heatmap[coords]
            priority_score = np.mean(zone_values)
            
            # Calculate bounding box
            y_min, y_max = coords[0].min(), coords[0].max()
            x_min, x_max = coords[1].min(), coords[1].max()
            
            high_priority_zones.append({
                'id': i,
                'center': center,
                'priority_score': float(priority_score),
                'bbox': (int(x_min), int(y_min), int(x_max), int(y_max)),
                'area': len(coords[0]),
                'coordinates': list(zip(coords[1], coords[0]))  # (x, y) format
            })
        
        # Sort by priority score
        high_priority_zones.sort(key=lambda x: x['priority_score'], reverse=True)
        
        return high_priority_zones
