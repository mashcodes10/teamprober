"""
Building damage assessment module for disaster response.
"""

import numpy as np
import torch
import torch.nn as nn
from typing import Dict, Any, List, Tuple
from pathlib import Path

from ..utils.config import Config
from ..utils.logger import get_logger

logger = get_logger(__name__)


class DamageAssessmentModel(nn.Module):
    """
    Neural network model for building damage assessment.
    """
    
    def __init__(self, input_channels: int = 3, num_damage_classes: int = 5):
        super().__init__()
        
        # Encoder
        self.encoder = nn.Sequential(
            nn.Conv2d(input_channels, 64, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, 64, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            
            nn.Conv2d(64, 128, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(128, 128, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            
            nn.Conv2d(128, 256, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(256, 256, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )
        
        # Decoder
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(256, 128, 2, stride=2),
            nn.ReLU(),
            nn.Conv2d(128, 128, 3, padding=1),
            nn.ReLU(),
            
            nn.ConvTranspose2d(128, 64, 2, stride=2),
            nn.ReLU(),
            nn.Conv2d(64, 64, 3, padding=1),
            nn.ReLU(),
            
            nn.ConvTranspose2d(64, 32, 2, stride=2),
            nn.ReLU(),
            nn.Conv2d(32, num_damage_classes, 1),
        )
        
    def forward(self, x):
        features = self.encoder(x)
        damage_map = self.decoder(features)
        return damage_map


class DamageAssessor:
    """
    Assesses building damage from aerial images.
    """
    
    def __init__(self, config: Config):
        self.config = config
        self.device = torch.device(config.device)
        
        # Initialize model
        self.model = DamageAssessmentModel()
        self.model.to(self.device)
        
        # Load pre-trained weights if available
        model_path = config.get('damage_model_path')
        if model_path and Path(model_path).exists():
            self.load_model(model_path)
        else:
            logger.warning("No pre-trained damage model found. Using random weights.")
        
        # Damage class definitions
        self.damage_classes = {
            0: 'no_damage',
            1: 'minor_damage', 
            2: 'moderate_damage',
            3: 'severe_damage',
            4: 'destroyed'
        }
        
        # Damage severity weights (higher = more likely to have survivors)
        self.damage_weights = {
            'no_damage': 0.1,      # Low priority - likely evacuated
            'minor_damage': 0.8,   # High priority - people might be trapped
            'moderate_damage': 0.9, # Very high priority - likely survivors
            'severe_damage': 0.7,  # High priority - some survivors possible
            'destroyed': 0.2       # Low priority - unlikely survivors
        }
        
        self.model.eval()
        logger.info("DamageAssessor initialized")
    
    def load_model(self, model_path: str):
        """Load pre-trained model weights."""
        try:
            checkpoint = torch.load(model_path, map_location=self.device)
            self.model.load_state_dict(checkpoint['model_state_dict'])
            logger.info(f"Loaded damage model from {model_path}")
        except Exception as e:
            logger.error(f"Failed to load damage model: {e}")
    
    def analyze(self, image: np.ndarray) -> Dict[str, Any]:
        """
        Analyze building damage in the image.
        
        Args:
            image: Input aerial image (H, W, C)
            
        Returns:
            Dictionary containing damage analysis results
        """
        logger.debug(f"Analyzing damage for image shape: {image.shape}")
        
        # Preprocess image
        input_tensor = self._preprocess_image(image)
        
        with torch.no_grad():
            # Get damage predictions
            damage_logits = self.model(input_tensor)
            damage_probs = torch.softmax(damage_logits, dim=1)
            
            # Convert to numpy
            damage_probs = damage_probs.cpu().numpy()[0]  # Remove batch dimension
            damage_pred = np.argmax(damage_probs, axis=0)
            
            # Calculate confidence
            confidence = np.max(damage_probs, axis=0)
            avg_confidence = np.mean(confidence)
            
            # Generate damage heatmap
            damage_heatmap = self._create_damage_heatmap(damage_pred, damage_probs)
            
            # Extract damage statistics
            damage_stats = self._calculate_damage_stats(damage_pred, damage_probs)
            
            # Find damaged buildings
            damaged_buildings = self._find_damaged_buildings(damage_pred, damage_probs)
        
        result = {
            'heatmap': damage_heatmap,
            'damage_map': damage_pred,
            'damage_probs': damage_probs,
            'confidence': avg_confidence,
            'damage_stats': damage_stats,
            'damaged_buildings': damaged_buildings,
            'damage_types': list(set(damage_pred.flatten()))
        }
        
        logger.debug(f"Damage analysis complete. Found {len(damaged_buildings)} damaged buildings")
        return result
    
    def _preprocess_image(self, image: np.ndarray) -> torch.Tensor:
        """Preprocess image for model input."""
        # Convert to tensor and normalize
        if image.dtype != np.float32:
            image = image.astype(np.float32) / 255.0
        
        # Add batch dimension and convert to CHW format
        image_tensor = torch.from_numpy(image).permute(2, 0, 1).unsqueeze(0)
        image_tensor = image_tensor.to(self.device)
        
        return image_tensor
    
    def _create_damage_heatmap(self, damage_pred: np.ndarray, damage_probs: np.ndarray) -> np.ndarray:
        """Create heatmap based on damage severity and survivor likelihood."""
        heatmap = np.zeros_like(damage_pred, dtype=np.float32)
        
        for class_id, class_name in self.damage_classes.items():
            mask = damage_pred == class_id
            weight = self.damage_weights[class_name]
            heatmap[mask] = weight
        
        return heatmap
    
    def _calculate_damage_stats(self, damage_pred: np.ndarray, damage_probs: np.ndarray) -> Dict[str, Any]:
        """Calculate damage statistics."""
        total_pixels = damage_pred.size
        stats = {}
        
        for class_id, class_name in self.damage_classes.items():
            count = np.sum(damage_pred == class_id)
            percentage = (count / total_pixels) * 100
            stats[class_name] = {
                'count': int(count),
                'percentage': float(percentage)
            }
        
        return stats
    
    def _find_damaged_buildings(self, damage_pred: np.ndarray, damage_probs: np.ndarray) -> List[Dict[str, Any]]:
        """Find individual damaged buildings."""
        from scipy.ndimage import label, center_of_mass
        
        # Create binary mask for damaged areas (moderate, severe, destroyed)
        damaged_mask = np.isin(damage_pred, [2, 3, 4])
        
        # Find connected components
        labeled_array, num_features = label(damaged_mask)
        
        damaged_buildings = []
        for i in range(1, num_features + 1):
            # Get coordinates of this building
            coords = np.where(labeled_array == i)
            if len(coords[0]) == 0:
                continue
            
            # Calculate center of mass
            center = center_of_mass(labeled_array == i)
            
            # Get damage class for this building
            building_damage = damage_pred[coords]
            most_common_damage = np.bincount(building_damage).argmax()
            damage_class = self.damage_classes[most_common_damage]
            
            # Calculate confidence
            building_probs = damage_probs[:, coords[0], coords[1]]
            confidence = np.mean(np.max(building_probs, axis=0))
            
            # Calculate bounding box
            y_min, y_max = coords[0].min(), coords[0].max()
            x_min, x_max = coords[1].min(), coords[1].max()
            
            damaged_buildings.append({
                'id': i,
                'center': center,
                'damage_class': damage_class,
                'confidence': float(confidence),
                'bbox': (int(x_min), int(y_min), int(x_max), int(y_max)),
                'area': len(coords[0]),
                'survivor_likelihood': self.damage_weights[damage_class]
            })
        
        # Sort by survivor likelihood
        damaged_buildings.sort(key=lambda x: x['survivor_likelihood'], reverse=True)
        
        return damaged_buildings
