"""
Temporal analysis module for disaster response.
"""

import numpy as np
from datetime import datetime, timedelta
from typing import Dict, Any, Optional, List
import json
from pathlib import Path

from ..utils.config import Config
from ..utils.logger import get_logger

logger = get_logger(__name__)


class TemporalAnalyzer:
    """
    Analyzes temporal factors for survivor detection.
    """
    
    def __init__(self, config: Config):
        self.config = config
        
        # Temporal analysis parameters
        self.time_decay_factor = config.get('temporal.time_decay_factor', 0.1)
        self.urgency_threshold = config.get('temporal.urgency_threshold', 24)  # hours
        self.coverage_history_path = config.get('temporal.coverage_history_path', 'coverage_history.json')
        
        # Load coverage history
        self.coverage_history = self._load_coverage_history()
        
        logger.info("TemporalAnalyzer initialized")
    
    def analyze(self, image: np.ndarray, metadata: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """
        Analyze temporal factors for survivor detection.
        
        Args:
            image: Input aerial image (H, W, C)
            metadata: Optional metadata including timestamp, location, etc.
            
        Returns:
            Dictionary containing temporal analysis results
        """
        logger.debug(f"Analyzing temporal factors for image shape: {image.shape}")
        
        # Extract temporal information
        current_time = self._get_current_time(metadata)
        location = self._get_location(metadata)
        
        # Calculate time since last coverage
        time_since_coverage = self._calculate_time_since_coverage(location, current_time)
        
        # Calculate urgency score
        urgency_score = self._calculate_urgency_score(time_since_coverage)
        
        # Generate temporal heatmap
        temporal_heatmap = self._generate_temporal_heatmap(image, time_since_coverage, urgency_score)
        
        # Analyze temporal patterns
        temporal_patterns = self._analyze_temporal_patterns(location, current_time)
        
        # Update coverage history
        self._update_coverage_history(location, current_time)
        
        result = {
            'heatmap': temporal_heatmap,
            'time_since_coverage': time_since_coverage,
            'urgency_score': urgency_score,
            'temporal_patterns': temporal_patterns,
            'confidence': self._calculate_confidence(time_since_coverage, urgency_score),
            'coverage_frequency': self._calculate_coverage_frequency(location)
        }
        
        logger.debug(f"Temporal analysis complete. Time since coverage: {time_since_coverage:.2f} hours")
        return result
    
    def _get_current_time(self, metadata: Optional[Dict[str, Any]]) -> datetime:
        """Get current timestamp from metadata or system time."""
        if metadata and 'timestamp' in metadata:
            timestamp = metadata['timestamp']
            if isinstance(timestamp, str):
                return datetime.fromisoformat(timestamp)
            elif isinstance(timestamp, datetime):
                return timestamp
            else:
                return datetime.fromtimestamp(timestamp)
        else:
            return datetime.now()
    
    def _get_location(self, metadata: Optional[Dict[str, Any]]) -> Optional[str]:
        """Get location from metadata."""
        if metadata and 'location' in metadata:
            return metadata['location']
        return None
    
    def _calculate_time_since_coverage(self, location: Optional[str], current_time: datetime) -> float:
        """Calculate time since last coverage of this location."""
        if not location or location not in self.coverage_history:
            # If no history, assume very recent coverage (low priority)
            return 0.1
        
        last_coverage = self.coverage_history[location]['last_coverage']
        if isinstance(last_coverage, str):
            last_coverage = datetime.fromisoformat(last_coverage)
        
        time_diff = current_time - last_coverage
        return time_diff.total_seconds() / 3600  # Convert to hours
    
    def _calculate_urgency_score(self, time_since_coverage: float) -> float:
        """Calculate urgency score based on time since coverage."""
        # Exponential decay: urgency increases with time
        urgency_score = 1.0 - np.exp(-self.time_decay_factor * time_since_coverage)
        
        # Apply threshold for very urgent cases
        if time_since_coverage > self.urgency_threshold:
            urgency_score = min(1.0, urgency_score * 1.5)
        
        return urgency_score
    
    def _generate_temporal_heatmap(self, image: np.ndarray, time_since_coverage: float, 
                                  urgency_score: float) -> np.ndarray:
        """Generate temporal heatmap based on coverage history."""
        # Create base heatmap with urgency score
        heatmap = np.full(image.shape[:2], urgency_score, dtype=np.float32)
        
        # Apply spatial variation based on image content
        # Areas with more complex structures (likely to change) get higher priority
        gray = np.mean(image, axis=2)
        edges = self._detect_edges(gray)
        
        # Increase priority in areas with more edges (more complex structures)
        edge_factor = edges / (edges.max() + 1e-6)
        heatmap = heatmap * (1.0 + 0.3 * edge_factor)
        
        # Apply Gaussian smoothing
        from scipy.ndimage import gaussian_filter
        heatmap = gaussian_filter(heatmap, sigma=2.0)
        
        return heatmap
    
    def _detect_edges(self, image: np.ndarray) -> np.ndarray:
        """Detect edges in the image."""
        import cv2
        edges = cv2.Canny(image.astype(np.uint8), 50, 150)
        return edges.astype(np.float32)
    
    def _analyze_temporal_patterns(self, location: Optional[str], current_time: datetime) -> Dict[str, Any]:
        """Analyze temporal patterns for the location."""
        if not location or location not in self.coverage_history:
            return {
                'coverage_frequency': 0.0,
                'last_coverage': None,
                'coverage_trend': 'unknown',
                'seasonal_pattern': 'unknown'
            }
        
        history = self.coverage_history[location]
        coverage_times = [datetime.fromisoformat(t) if isinstance(t, str) else t 
                         for t in history['coverage_times']]
        
        # Calculate coverage frequency (coverage per day)
        if len(coverage_times) > 1:
            time_span = (max(coverage_times) - min(coverage_times)).total_seconds() / 86400  # days
            coverage_frequency = len(coverage_times) / max(time_span, 1.0)
        else:
            coverage_frequency = 0.0
        
        # Analyze coverage trend
        if len(coverage_times) >= 3:
            recent_times = coverage_times[-3:]
            intervals = [(recent_times[i+1] - recent_times[i]).total_seconds() / 3600 
                        for i in range(len(recent_times)-1)]
            avg_interval = np.mean(intervals)
            
            if avg_interval < 6:  # Less than 6 hours
                trend = 'increasing'
            elif avg_interval > 24:  # More than 24 hours
                trend = 'decreasing'
            else:
                trend = 'stable'
        else:
            trend = 'unknown'
        
        # Analyze seasonal patterns (if we have enough data)
        if len(coverage_times) >= 7:
            hours = [t.hour for t in coverage_times]
            if np.std(hours) < 2:  # Low variance in hours
                seasonal_pattern = 'consistent_timing'
            else:
                seasonal_pattern = 'variable_timing'
        else:
            seasonal_pattern = 'unknown'
        
        return {
            'coverage_frequency': float(coverage_frequency),
            'last_coverage': history['last_coverage'],
            'coverage_trend': trend,
            'seasonal_pattern': seasonal_pattern,
            'total_coverage_count': len(coverage_times)
        }
    
    def _update_coverage_history(self, location: Optional[str], current_time: datetime):
        """Update coverage history with current coverage."""
        if not location:
            return
        
        if location not in self.coverage_history:
            self.coverage_history[location] = {
                'last_coverage': current_time.isoformat(),
                'coverage_times': [current_time.isoformat()],
                'first_coverage': current_time.isoformat()
            }
        else:
            self.coverage_history[location]['last_coverage'] = current_time.isoformat()
            self.coverage_history[location]['coverage_times'].append(current_time.isoformat())
            
            # Keep only last 100 coverage times to prevent memory issues
            if len(self.coverage_history[location]['coverage_times']) > 100:
                self.coverage_history[location]['coverage_times'] = \
                    self.coverage_history[location]['coverage_times'][-100:]
        
        # Save updated history
        self._save_coverage_history()
    
    def _calculate_coverage_frequency(self, location: Optional[str]) -> float:
        """Calculate coverage frequency for a location."""
        if not location or location not in self.coverage_history:
            return 0.0
        
        history = self.coverage_history[location]
        coverage_times = [datetime.fromisoformat(t) if isinstance(t, str) else t 
                         for t in history['coverage_times']]
        
        if len(coverage_times) < 2:
            return 0.0
        
        time_span = (max(coverage_times) - min(coverage_times)).total_seconds() / 86400  # days
        return len(coverage_times) / max(time_span, 1.0)
    
    def _calculate_confidence(self, time_since_coverage: float, urgency_score: float) -> float:
        """Calculate confidence in temporal analysis."""
        # Higher confidence when we have clear temporal signals
        if time_since_coverage > self.urgency_threshold:
            return 0.9  # High confidence for urgent cases
        elif time_since_coverage > 1.0:  # More than 1 hour
            return 0.7  # Medium confidence
        else:
            return 0.5  # Lower confidence for recent coverage
    
    def _load_coverage_history(self) -> Dict[str, Any]:
        """Load coverage history from file."""
        history_path = Path(self.coverage_history_path)
        if history_path.exists():
            try:
                with open(history_path, 'r') as f:
                    return json.load(f)
            except Exception as e:
                logger.warning(f"Failed to load coverage history: {e}")
        
        return {}
    
    def _save_coverage_history(self):
        """Save coverage history to file."""
        history_path = Path(self.coverage_history_path)
        try:
            with open(history_path, 'w') as f:
                json.dump(self.coverage_history, f, indent=2)
        except Exception as e:
            logger.error(f"Failed to save coverage history: {e}")
    
    def get_coverage_statistics(self) -> Dict[str, Any]:
        """Get overall coverage statistics."""
        if not self.coverage_history:
            return {
                'total_locations': 0,
                'total_coverage_events': 0,
                'average_coverage_frequency': 0.0,
                'most_covered_location': None,
                'least_covered_location': None
            }
        
        total_locations = len(self.coverage_history)
        total_coverage_events = sum(len(loc['coverage_times']) 
                                   for loc in self.coverage_history.values())
        
        # Calculate average coverage frequency
        frequencies = [self._calculate_coverage_frequency(loc) 
                      for loc in self.coverage_history.keys()]
        avg_frequency = np.mean(frequencies) if frequencies else 0.0
        
        # Find most and least covered locations
        location_counts = {loc: len(data['coverage_times']) 
                          for loc, data in self.coverage_history.items()}
        
        most_covered = max(location_counts.items(), key=lambda x: x[1])[0] if location_counts else None
        least_covered = min(location_counts.items(), key=lambda x: x[1])[0] if location_counts else None
        
        return {
            'total_locations': total_locations,
            'total_coverage_events': total_coverage_events,
            'average_coverage_frequency': float(avg_frequency),
            'most_covered_location': most_covered,
            'least_covered_location': least_covered,
            'location_frequencies': location_counts
        }
