"""
Human presence detection module for disaster response.
"""

import numpy as np
import torch
import torch.nn as nn
import cv2
from typing import Dict, Any, List, Tuple
from pathlib import Path

from ..utils.config import Config
from ..utils.logger import get_logger

logger = get_logger(__name__)


class HumanPresenceModel(nn.Module):
    """
    Neural network model for human presence detection.
    """
    
    def __init__(self, input_channels: int = 3, num_classes: int = 3):
        super().__init__()
        
        # Backbone (ResNet-like architecture)
        self.backbone = nn.Sequential(
            # Block 1
            nn.Conv2d(input_channels, 64, 7, stride=2, padding=3),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(3, stride=2, padding=1),
            
            # Block 2
            self._make_layer(64, 64, 2),
            self._make_layer(64, 128, 2, stride=2),
            self._make_layer(128, 256, 2, stride=2),
            self._make_layer(256, 512, 2, stride=2),
        )
        
        # Detection head
        self.detection_head = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(256, num_classes)
        )
        
        # Segmentation head
        self.segmentation_head = nn.Sequential(
            nn.ConvTranspose2d(512, 256, 4, stride=2, padding=1),
            nn.ReLU(),
            nn.ConvTranspose2d(256, 128, 4, stride=2, padding=1),
            nn.ReLU(),
            nn.ConvTranspose2d(128, 64, 4, stride=2, padding=1),
            nn.ReLU(),
            nn.ConvTranspose2d(64, 32, 4, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, num_classes, 1)
        )
        
    def _make_layer(self, in_channels: int, out_channels: int, blocks: int, stride: int = 1):
        """Create a residual layer."""
        layers = []
        
        # First block with potential stride
        layers.append(nn.Conv2d(in_channels, out_channels, 3, stride=stride, padding=1))
        layers.append(nn.BatchNorm2d(out_channels))
        layers.append(nn.ReLU())
        
        # Remaining blocks
        for _ in range(1, blocks):
            layers.append(nn.Conv2d(out_channels, out_channels, 3, padding=1))
            layers.append(nn.BatchNorm2d(out_channels))
            layers.append(nn.ReLU())
        
        return nn.Sequential(*layers)
    
    def forward(self, x):
        features = self.backbone(x)
        
        # Detection output
        detection = self.detection_head(features)
        
        # Segmentation output
        segmentation = self.segmentation_head(features)
        
        return detection, segmentation


class HumanPresenceDetector:
    """
    Detects human presence and related objects in aerial images.
    """
    
    def __init__(self, config: Config):
        self.config = config
        self.device = torch.device(config.device)
        
        # Initialize model
        self.model = HumanPresenceModel()
        self.model.to(self.device)
        
        # Load pre-trained weights if available
        model_path = config.get('human_presence_model_path')
        if model_path and Path(model_path).exists():
            self.load_model(model_path)
        else:
            logger.warning("No pre-trained human presence model found. Using random weights.")
        
        # Object classes
        self.object_classes = {
            0: 'background',
            1: 'person',
            2: 'vehicle'
        }
        
        # Human presence indicators
        self.presence_indicators = {
            'person': 1.0,      # Direct human presence
            'vehicle': 0.7,     # Indirect human presence
            'background': 0.0   # No human presence
        }
        
        self.model.eval()
        logger.info("HumanPresenceDetector initialized")
    
    def load_model(self, model_path: str):
        """Load pre-trained model weights."""
        try:
            checkpoint = torch.load(model_path, map_location=self.device)
            self.model.load_state_dict(checkpoint['model_state_dict'])
            logger.info(f"Loaded human presence model from {model_path}")
        except Exception as e:
            logger.error(f"Failed to load human presence model: {e}")
    
    def detect(self, image: np.ndarray) -> Dict[str, Any]:
        """
        Detect human presence in the image.
        
        Args:
            image: Input aerial image (H, W, C)
            
        Returns:
            Dictionary containing human presence detection results
        """
        logger.debug(f"Detecting human presence for image shape: {image.shape}")
        
        # Preprocess image
        input_tensor = self._preprocess_image(image)
        
        with torch.no_grad():
            # Get predictions
            detection_logits, segmentation_logits = self.model(input_tensor)
            
            # Process detection output
            detection_probs = torch.softmax(detection_logits, dim=1)
            detection_pred = torch.argmax(detection_probs, dim=1)
            
            # Process segmentation output
            segmentation_probs = torch.softmax(segmentation_logits, dim=1)
            segmentation_pred = torch.argmax(segmentation_probs, dim=1)
            
            # Convert to numpy
            detection_probs = detection_probs.cpu().numpy()[0]
            detection_pred = detection_pred.cpu().numpy()[0]
            segmentation_probs = segmentation_probs.cpu().numpy()[0]
            segmentation_pred = segmentation_pred.cpu().numpy()[0]
        
        # Generate human presence heatmap
        presence_heatmap = self._create_presence_heatmap(segmentation_pred, segmentation_probs)
        
        # Find detected objects
        detected_objects = self._find_detected_objects(segmentation_pred, segmentation_probs)
        
        # Calculate confidence
        confidence = self._calculate_confidence(detection_probs, segmentation_probs)
        
        # Analyze human activity patterns
        activity_patterns = self._analyze_activity_patterns(image, detected_objects)
        
        result = {
            'heatmap': presence_heatmap,
            'segmentation_map': segmentation_pred,
            'segmentation_probs': segmentation_probs,
            'detected_objects': detected_objects,
            'confidence': confidence,
            'activity_patterns': activity_patterns,
            'presence_score': float(np.mean(presence_heatmap))
        }
        
        logger.debug(f"Human presence detection complete. Found {len(detected_objects)} objects")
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
    
    def _create_presence_heatmap(self, segmentation_pred: np.ndarray, 
                                segmentation_probs: np.ndarray) -> np.ndarray:
        """Create human presence heatmap."""
        heatmap = np.zeros_like(segmentation_pred, dtype=np.float32)
        
        for class_id, class_name in self.object_classes.items():
            mask = segmentation_pred == class_id
            weight = self.presence_indicators[class_name]
            heatmap[mask] = weight
        
        return heatmap
    
    def _find_detected_objects(self, segmentation_pred: np.ndarray, 
                              segmentation_probs: np.ndarray) -> List[Dict[str, Any]]:
        """Find individual detected objects."""
        from scipy.ndimage import label, center_of_mass
        
        detected_objects = []
        
        # Process each object class (excluding background)
        for class_id in [1, 2]:  # person, vehicle
            class_name = self.object_classes[class_id]
            
            # Create binary mask for this class
            class_mask = segmentation_pred == class_id
            
            # Find connected components
            labeled_array, num_features = label(class_mask)
            
            for i in range(1, num_features + 1):
                coords = np.where(labeled_array == i)
                if len(coords[0]) == 0:
                    continue
                
                # Calculate center of mass
                center = center_of_mass(labeled_array == i)
                
                # Calculate confidence for this object
                object_probs = segmentation_probs[class_id, coords[0], coords[1]]
                confidence = np.mean(object_probs)
                
                # Calculate bounding box
                y_min, y_max = coords[0].min(), coords[0].max()
                x_min, x_max = coords[1].min(), coords[1].max()
                
                # Filter out very small objects
                area = len(coords[0])
                if area < 10:  # Minimum area threshold
                    continue
                
                detected_objects.append({
                    'id': f"{class_name}_{i}",
                    'class': class_name,
                    'class_id': class_id,
                    'center': center,
                    'confidence': float(confidence),
                    'bbox': (int(x_min), int(y_min), int(x_max), int(y_max)),
                    'area': area,
                    'coordinates': list(zip(coords[1], coords[0]))
                })
        
        # Sort by confidence
        detected_objects.sort(key=lambda x: x['confidence'], reverse=True)
        
        return detected_objects
    
    def _calculate_confidence(self, detection_probs: np.ndarray, 
                            segmentation_probs: np.ndarray) -> float:
        """Calculate overall confidence in human presence detection."""
        # Detection confidence
        detection_confidence = np.max(detection_probs)
        
        # Segmentation confidence (average of max probabilities)
        segmentation_confidence = np.mean(np.max(segmentation_probs, axis=0))
        
        # Combined confidence
        combined_confidence = (detection_confidence + segmentation_confidence) / 2
        
        return float(combined_confidence)
    
    def _analyze_activity_patterns(self, image: np.ndarray, 
                                  detected_objects: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Analyze human activity patterns."""
        # Count objects by type
        object_counts = {}
        for obj in detected_objects:
            obj_class = obj['class']
            object_counts[obj_class] = object_counts.get(obj_class, 0) + 1
        
        # Calculate density
        total_area = image.shape[0] * image.shape[1]
        person_density = object_counts.get('person', 0) / (total_area / 10000)  # per 100x100 pixels
        vehicle_density = object_counts.get('vehicle', 0) / (total_area / 10000)
        
        # Analyze spatial distribution
        if detected_objects:
            centers = np.array([obj['center'] for obj in detected_objects])
            spatial_variance = np.var(centers, axis=0)
            spatial_spread = np.sqrt(np.sum(spatial_variance))
        else:
            spatial_spread = 0.0
        
        # Determine activity level
        total_objects = len(detected_objects)
        if total_objects == 0:
            activity_level = 'none'
        elif total_objects < 5:
            activity_level = 'low'
        elif total_objects < 15:
            activity_level = 'moderate'
        else:
            activity_level = 'high'
        
        return {
            'object_counts': object_counts,
            'person_density': float(person_density),
            'vehicle_density': float(vehicle_density),
            'spatial_spread': float(spatial_spread),
            'activity_level': activity_level,
            'total_objects': total_objects
        }
    
    def detect_emergency_signals(self, image: np.ndarray) -> List[Dict[str, Any]]:
        """Detect emergency signals (SOS, flares, etc.)."""
        # Convert to different color spaces for better signal detection
        hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
        lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)
        
        emergency_signals = []
        
        # Detect bright/red objects (potential flares, emergency signals)
        # Red color range in HSV
        lower_red1 = np.array([0, 50, 50])
        upper_red1 = np.array([10, 255, 255])
        lower_red2 = np.array([170, 50, 50])
        upper_red2 = np.array([180, 255, 255])
        
        red_mask1 = cv2.inRange(hsv, lower_red1, upper_red1)
        red_mask2 = cv2.inRange(hsv, lower_red2, upper_red2)
        red_mask = cv2.bitwise_or(red_mask1, red_mask2)
        
        # Detect bright objects
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        bright_mask = gray > 200  # Very bright pixels
        
        # Combine masks
        emergency_mask = cv2.bitwise_or(red_mask, bright_mask.astype(np.uint8) * 255)
        
        # Find contours
        contours, _ = cv2.findContours(emergency_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        for i, contour in enumerate(contours):
            area = cv2.contourArea(contour)
            if area < 20:  # Filter out very small signals
                continue
            
            # Calculate bounding rectangle
            x, y, w, h = cv2.boundingRect(contour)
            
            # Calculate signal strength (brightness)
            roi = gray[y:y+h, x:x+w]
            signal_strength = np.mean(roi)
            
            emergency_signals.append({
                'id': f"emergency_signal_{i}",
                'type': 'emergency_signal',
                'bbox': (x, y, x + w, y + h),
                'area': int(area),
                'signal_strength': float(signal_strength),
                'center': (x + w // 2, y + h // 2)
            })
        
        return emergency_signals
