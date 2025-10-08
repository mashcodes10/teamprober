"""
Accessibility analysis module for disaster response.
"""

import numpy as np
import cv2
from typing import Dict, Any, List, Tuple
from pathlib import Path

from ..utils.config import Config
from ..utils.logger import get_logger

logger = get_logger(__name__)


class AccessibilityAnalyzer:
    """
    Analyzes accessibility of areas for rescue operations.
    """
    
    def __init__(self, config: Config):
        self.config = config
        
        # Accessibility parameters
        self.road_width_threshold = config.get('accessibility.road_width_threshold', 3.0)  # meters
        self.obstacle_height_threshold = config.get('accessibility.obstacle_height_threshold', 2.0)  # meters
        self.clearance_radius = config.get('accessibility.clearance_radius', 10)  # pixels
        
        # Accessibility weights
        self.accessibility_weights = {
            'road_access': 0.4,
            'obstacle_density': 0.3,
            'terrain_roughness': 0.2,
            'water_barriers': 0.1
        }
        
        logger.info("AccessibilityAnalyzer initialized")
    
    def analyze(self, image: np.ndarray) -> Dict[str, Any]:
        """
        Analyze accessibility of areas in the image.
        
        Args:
            image: Input aerial image (H, W, C)
            
        Returns:
            Dictionary containing accessibility analysis results
        """
        logger.debug(f"Analyzing accessibility for image shape: {image.shape}")
        
        # Extract different accessibility factors
        road_access = self._analyze_road_access(image)
        obstacle_density = self._analyze_obstacle_density(image)
        terrain_roughness = self._analyze_terrain_roughness(image)
        water_barriers = self._analyze_water_barriers(image)
        
        # Combine accessibility factors
        accessibility_heatmap = self._combine_accessibility_factors(
            road_access, obstacle_density, terrain_roughness, water_barriers
        )
        
        # Find accessible zones
        accessible_zones = self._find_accessible_zones(accessibility_heatmap)
        
        # Calculate overall confidence
        confidence = self._calculate_confidence(road_access, obstacle_density, 
                                             terrain_roughness, water_barriers)
        
        result = {
            'heatmap': accessibility_heatmap,
            'road_access': road_access,
            'obstacle_density': obstacle_density,
            'terrain_roughness': terrain_roughness,
            'water_barriers': water_barriers,
            'accessible_zones': accessible_zones,
            'confidence': confidence,
            'obstacles': self._identify_obstacles(image)
        }
        
        logger.debug(f"Accessibility analysis complete. Found {len(accessible_zones)} accessible zones")
        return result
    
    def _analyze_road_access(self, image: np.ndarray) -> np.ndarray:
        """Analyze road accessibility."""
        # Convert to grayscale
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        
        # Detect roads using edge detection and morphological operations
        edges = cv2.Canny(gray, 50, 150)
        
        # Dilate edges to connect road segments
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        dilated = cv2.dilate(edges, kernel, iterations=2)
        
        # Find road-like structures (long, connected lines)
        lines = cv2.HoughLinesP(dilated, 1, np.pi/180, threshold=50, 
                               minLineLength=30, maxLineGap=10)
        
        # Create road accessibility map
        road_map = np.zeros_like(gray, dtype=np.float32)
        
        if lines is not None:
            for line in lines:
                x1, y1, x2, y2 = line[0]
                cv2.line(road_map, (x1, y1), (x2, y2), 1.0, 3)
        
        # Apply distance transform to create accessibility gradient
        road_access = cv2.distanceTransform((road_map > 0).astype(np.uint8), 
                                          cv2.DIST_L2, 5)
        
        # Normalize to [0, 1]
        if road_access.max() > 0:
            road_access = road_access / road_access.max()
        
        return road_access
    
    def _analyze_obstacle_density(self, image: np.ndarray) -> np.ndarray:
        """Analyze obstacle density (debris, collapsed structures, etc.)."""
        # Convert to grayscale
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        
        # Detect edges and corners (potential obstacles)
        edges = cv2.Canny(gray, 30, 100)
        corners = cv2.cornerHarris(gray, 2, 3, 0.04)
        corners = cv2.dilate(corners, None)
        
        # Combine edge and corner information
        obstacle_map = np.maximum(edges, (corners > 0.01 * corners.max()).astype(np.uint8) * 255)
        
        # Apply Gaussian blur to create density map
        obstacle_density = cv2.GaussianBlur(obstacle_map.astype(np.float32), (15, 15), 0)
        
        # Normalize to [0, 1] and invert (higher density = lower accessibility)
        if obstacle_density.max() > 0:
            obstacle_density = 1.0 - (obstacle_density / obstacle_density.max())
        
        return obstacle_density
    
    def _analyze_terrain_roughness(self, image: np.ndarray) -> np.ndarray:
        """Analyze terrain roughness using texture analysis."""
        # Convert to grayscale
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        
        # Calculate local binary pattern for texture analysis
        from skimage.feature import local_binary_pattern
        
        # Use LBP to detect texture variations
        radius = 3
        n_points = 8 * radius
        lbp = local_binary_pattern(gray, n_points, radius, method='uniform')
        
        # Calculate local variance as roughness measure
        kernel = np.ones((10, 10), np.float32) / 100
        local_mean = cv2.filter2D(lbp.astype(np.float32), -1, kernel)
        local_variance = cv2.filter2D((lbp - local_mean) ** 2, -1, kernel)
        
        # Normalize and invert (higher roughness = lower accessibility)
        if local_variance.max() > 0:
            terrain_roughness = 1.0 - (local_variance / local_variance.max())
        
        return terrain_roughness
    
    def _analyze_water_barriers(self, image: np.ndarray) -> np.ndarray:
        """Analyze water barriers (flooded areas, rivers, etc.)."""
        # Convert to HSV for better water detection
        hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
        
        # Define water color range (blue/cyan tones)
        lower_water = np.array([100, 50, 50])
        upper_water = np.array([130, 255, 255])
        
        # Create water mask
        water_mask = cv2.inRange(hsv, lower_water, upper_water)
        
        # Apply morphological operations to clean up the mask
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        water_mask = cv2.morphologyEx(water_mask, cv2.MORPH_CLOSE, kernel)
        water_mask = cv2.morphologyEx(water_mask, cv2.MORPH_OPEN, kernel)
        
        # Create water barrier map (water = low accessibility)
        water_barriers = 1.0 - (water_mask.astype(np.float32) / 255.0)
        
        return water_barriers
    
    def _combine_accessibility_factors(self, road_access: np.ndarray, obstacle_density: np.ndarray,
                                     terrain_roughness: np.ndarray, water_barriers: np.ndarray) -> np.ndarray:
        """Combine all accessibility factors into a single heatmap."""
        # Ensure all maps have the same shape
        target_shape = road_access.shape
        obstacle_density = self._resize_to_shape(obstacle_density, target_shape)
        terrain_roughness = self._resize_to_shape(terrain_roughness, target_shape)
        water_barriers = self._resize_to_shape(water_barriers, target_shape)
        
        # Weighted combination
        accessibility_heatmap = (
            self.accessibility_weights['road_access'] * road_access +
            self.accessibility_weights['obstacle_density'] * obstacle_density +
            self.accessibility_weights['terrain_roughness'] * terrain_roughness +
            self.accessibility_weights['water_barriers'] * water_barriers
        )
        
        # Apply smoothing
        accessibility_heatmap = cv2.GaussianBlur(accessibility_heatmap, (5, 5), 0)
        
        return accessibility_heatmap
    
    def _resize_to_shape(self, array: np.ndarray, target_shape: Tuple[int, int]) -> np.ndarray:
        """Resize array to target shape."""
        if array.shape == target_shape:
            return array
        return cv2.resize(array, (target_shape[1], target_shape[0]))
    
    def _find_accessible_zones(self, accessibility_heatmap: np.ndarray) -> List[Dict[str, Any]]:
        """Find accessible zones in the heatmap."""
        from scipy.ndimage import label, center_of_mass
        
        # Threshold the heatmap
        threshold = self.config.get('accessibility_threshold', 0.6)
        binary_map = accessibility_heatmap > threshold
        
        # Find connected components
        labeled_array, num_features = label(binary_map)
        
        accessible_zones = []
        for i in range(1, num_features + 1):
            coords = np.where(labeled_array == i)
            if len(coords[0]) == 0:
                continue
            
            # Calculate center of mass
            center = center_of_mass(labeled_array == i)
            
            # Calculate accessibility score
            zone_values = accessibility_heatmap[coords]
            accessibility_score = np.mean(zone_values)
            
            # Calculate bounding box
            y_min, y_max = coords[0].min(), coords[0].max()
            x_min, x_max = coords[1].min(), coords[1].max()
            
            accessible_zones.append({
                'id': i,
                'center': center,
                'accessibility_score': float(accessibility_score),
                'bbox': (int(x_min), int(y_min), int(x_max), int(y_max)),
                'area': len(coords[0]),
                'coordinates': list(zip(coords[1], coords[0]))
            })
        
        # Sort by accessibility score
        accessible_zones.sort(key=lambda x: x['accessibility_score'], reverse=True)
        
        return accessible_zones
    
    def _calculate_confidence(self, road_access: np.ndarray, obstacle_density: np.ndarray,
                            terrain_roughness: np.ndarray, water_barriers: np.ndarray) -> float:
        """Calculate overall confidence in accessibility analysis."""
        # Calculate variance as a measure of confidence
        # Higher variance = more confident (clear distinctions)
        variances = [
            np.var(road_access),
            np.var(obstacle_density),
            np.var(terrain_roughness),
            np.var(water_barriers)
        ]
        
        # Weighted average of variances
        weights = list(self.accessibility_weights.values())
        weighted_variance = np.average(variances, weights=weights)
        
        # Normalize to [0, 1] range
        confidence = min(1.0, weighted_variance * 10)  # Scale factor
        
        return float(confidence)
    
    def _identify_obstacles(self, image: np.ndarray) -> List[Dict[str, Any]]:
        """Identify specific obstacles in the image."""
        # Convert to grayscale
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        
        # Detect contours (potential obstacles)
        edges = cv2.Canny(gray, 50, 150)
        contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        obstacles = []
        for i, contour in enumerate(contours):
            area = cv2.contourArea(contour)
            if area < 100:  # Filter out small contours
                continue
            
            # Calculate bounding rectangle
            x, y, w, h = cv2.boundingRect(contour)
            
            # Calculate aspect ratio
            aspect_ratio = w / h if h > 0 else 0
            
            # Classify obstacle type based on shape
            if aspect_ratio > 3:
                obstacle_type = 'debris_line'
            elif aspect_ratio < 0.3:
                obstacle_type = 'vertical_barrier'
            elif area > 1000:
                obstacle_type = 'large_obstacle'
            else:
                obstacle_type = 'small_obstacle'
            
            obstacles.append({
                'id': i,
                'type': obstacle_type,
                'area': int(area),
                'bbox': (x, y, x + w, y + h),
                'aspect_ratio': float(aspect_ratio),
                'center': (x + w // 2, y + h // 2)
            })
        
        return obstacles
