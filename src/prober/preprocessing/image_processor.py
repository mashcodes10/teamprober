"""
Image preprocessing module for aerial image analysis.
"""

import numpy as np
import cv2
from typing import Dict, Any, Optional, Tuple, Union
from pathlib import Path
import rasterio
from PIL import Image

from ..utils.config import Config
from ..utils.logger import get_logger

logger = get_logger(__name__)


class ImageProcessor:
    """
    Handles preprocessing of aerial images for survivor detection.
    """
    
    def __init__(self, config: Config):
        self.config = config
        
        # Image processing parameters
        self.target_size = config.get('preprocessing.target_size', (512, 512))
        self.normalize = config.get('preprocessing.normalize', True)
        self.enhance_contrast = config.get('preprocessing.enhance_contrast', True)
        self.remove_noise = config.get('preprocessing.remove_noise', True)
        
        logger.info(f"ImageProcessor initialized with target size: {self.target_size}")
    
    def load_image(self, image_path: Union[str, Path]) -> np.ndarray:
        """
        Load image from file path.
        
        Args:
            image_path: Path to the image file
            
        Returns:
            Loaded image as numpy array (H, W, C)
        """
        image_path = Path(image_path)
        logger.debug(f"Loading image: {image_path}")
        
        try:
            # Try different loading methods based on file extension
            if image_path.suffix.lower() in ['.tif', '.tiff']:
                # Use rasterio for geospatial images
                with rasterio.open(image_path) as src:
                    image = src.read()
                    # Convert from (C, H, W) to (H, W, C)
                    image = np.transpose(image, (1, 2, 0))
            else:
                # Use PIL for standard image formats
                with Image.open(image_path) as img:
                    image = np.array(img)
            
            # Ensure 3-channel RGB image
            if len(image.shape) == 2:
                image = np.stack([image] * 3, axis=-1)
            elif image.shape[2] > 3:
                # Use first 3 channels for RGB
                image = image[:, :, :3]
            
            logger.debug(f"Loaded image shape: {image.shape}")
            return image
            
        except Exception as e:
            logger.error(f"Failed to load image {image_path}: {e}")
            raise
    
    def preprocess(self, image: np.ndarray, metadata: Optional[Dict[str, Any]] = None) -> np.ndarray:
        """
        Preprocess image for analysis.
        
        Args:
            image: Input image (H, W, C)
            metadata: Optional metadata about the image
            
        Returns:
            Preprocessed image
        """
        logger.debug(f"Preprocessing image shape: {image.shape}")
        
        # Convert to float32 if needed
        if image.dtype != np.float32:
            image = image.astype(np.float32)
        
        # Resize image if needed
        if self.target_size and image.shape[:2] != self.target_size:
            image = self._resize_image(image, self.target_size)
        
        # Enhance contrast if enabled
        if self.enhance_contrast:
            image = self._enhance_contrast(image)
        
        # Remove noise if enabled
        if self.remove_noise:
            image = self._remove_noise(image)
        
        # Normalize if enabled
        if self.normalize:
            image = self._normalize_image(image)
        
        logger.debug(f"Preprocessed image shape: {image.shape}")
        return image
    
    def _resize_image(self, image: np.ndarray, target_size: Tuple[int, int]) -> np.ndarray:
        """Resize image to target size."""
        height, width = target_size
        resized = cv2.resize(image, (width, height), interpolation=cv2.INTER_LINEAR)
        return resized
    
    def _enhance_contrast(self, image: np.ndarray) -> np.ndarray:
        """Enhance image contrast using CLAHE."""
        # Convert to LAB color space
        lab = cv2.cvtColor(image.astype(np.uint8), cv2.COLOR_RGB2LAB)
        
        # Apply CLAHE to L channel
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        lab[:, :, 0] = clahe.apply(lab[:, :, 0])
        
        # Convert back to RGB
        enhanced = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
        return enhanced.astype(np.float32)
    
    def _remove_noise(self, image: np.ndarray) -> np.ndarray:
        """Remove noise from image."""
        # Apply bilateral filter to reduce noise while preserving edges
        denoised = cv2.bilateralFilter(image.astype(np.uint8), 9, 75, 75)
        return denoised.astype(np.float32)
    
    def _normalize_image(self, image: np.ndarray) -> np.ndarray:
        """Normalize image to [0, 1] range."""
        if image.max() > 1.0:
            image = image / 255.0
        return image
    
    def extract_patches(self, image: np.ndarray, patch_size: Tuple[int, int] = (256, 256),
                       overlap: float = 0.5) -> list:
        """
        Extract overlapping patches from image.
        
        Args:
            image: Input image (H, W, C)
            patch_size: Size of patches (height, width)
            overlap: Overlap ratio between patches
            
        Returns:
            List of patches with metadata
        """
        patches = []
        h, w = image.shape[:2]
        patch_h, patch_w = patch_size
        
        # Calculate step size based on overlap
        step_h = int(patch_h * (1 - overlap))
        step_w = int(patch_w * (1 - overlap))
        
        for y in range(0, h - patch_h + 1, step_h):
            for x in range(0, w - patch_w + 1, step_w):
                patch = image[y:y+patch_h, x:x+patch_w]
                
                # Calculate patch coordinates
                patch_metadata = {
                    'top_left': (x, y),
                    'bottom_right': (x + patch_w, y + patch_h),
                    'center': (x + patch_w // 2, y + patch_h // 2),
                    'size': patch_size
                }
                
                patches.append({
                    'patch': patch,
                    'metadata': patch_metadata
                })
        
        logger.debug(f"Extracted {len(patches)} patches from image")
        return patches
    
    def stitch_patches(self, patches: list, original_size: Tuple[int, int]) -> np.ndarray:
        """
        Stitch patches back into full image.
        
        Args:
            patches: List of patches with metadata
            original_size: Original image size (height, width)
            
        Returns:
            Stitched image
        """
        h, w = original_size
        c = patches[0]['patch'].shape[2] if len(patches) > 0 else 3
        
        # Initialize output image
        stitched = np.zeros((h, w, c), dtype=np.float32)
        count_map = np.zeros((h, w), dtype=np.float32)
        
        for patch_data in patches:
            patch = patch_data['patch']
            metadata = patch_data['metadata']
            
            x1, y1 = metadata['top_left']
            x2, y2 = metadata['bottom_right']
            
            # Add patch to stitched image
            stitched[y1:y2, x1:x2] += patch
            count_map[y1:y2, x1:x2] += 1
        
        # Average overlapping regions
        count_map[count_map == 0] = 1  # Avoid division by zero
        stitched = stitched / count_map[:, :, np.newaxis]
        
        return stitched
    
    def detect_image_quality(self, image: np.ndarray) -> Dict[str, Any]:
        """
        Detect image quality metrics.
        
        Args:
            image: Input image (H, W, C)
            
        Returns:
            Dictionary containing quality metrics
        """
        # Convert to grayscale for analysis
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image.astype(np.uint8), cv2.COLOR_RGB2GRAY)
        else:
            gray = image.astype(np.uint8)
        
        # Calculate sharpness (Laplacian variance)
        laplacian_var = cv2.Laplacian(gray, cv2.CV_64F).var()
        
        # Calculate brightness
        brightness = np.mean(gray)
        
        # Calculate contrast (standard deviation)
        contrast = np.std(gray)
        
        # Calculate noise level (using high-frequency components)
        noise_level = self._estimate_noise_level(gray)
        
        # Calculate dynamic range
        dynamic_range = np.max(gray) - np.min(gray)
        
        # Overall quality score
        quality_score = self._calculate_quality_score(laplacian_var, contrast, noise_level)
        
        return {
            'sharpness': float(laplacian_var),
            'brightness': float(brightness),
            'contrast': float(contrast),
            'noise_level': float(noise_level),
            'dynamic_range': float(dynamic_range),
            'quality_score': float(quality_score),
            'is_good_quality': quality_score > 0.7
        }
    
    def _estimate_noise_level(self, image: np.ndarray) -> float:
        """Estimate noise level in the image."""
        # Use high-pass filter to extract noise
        kernel = np.array([[-1, -1, -1], [-1, 8, -1], [-1, -1, -1]])
        noise = cv2.filter2D(image, -1, kernel)
        return np.std(noise)
    
    def _calculate_quality_score(self, sharpness: float, contrast: float, noise: float) -> float:
        """Calculate overall quality score."""
        # Normalize metrics to [0, 1] range
        sharpness_norm = min(1.0, sharpness / 1000.0)
        contrast_norm = min(1.0, contrast / 100.0)
        noise_norm = max(0.0, 1.0 - noise / 50.0)
        
        # Weighted combination
        quality_score = (0.4 * sharpness_norm + 0.4 * contrast_norm + 0.2 * noise_norm)
        return quality_score
    
    def correct_geometric_distortion(self, image: np.ndarray, 
                                   distortion_params: Optional[Dict[str, Any]] = None) -> np.ndarray:
        """
        Correct geometric distortion in aerial images.
        
        Args:
            image: Input image (H, W, C)
            distortion_params: Distortion correction parameters
            
        Returns:
            Corrected image
        """
        if distortion_params is None:
            # Use default parameters for typical aerial imagery
            distortion_params = {
                'k1': -0.1,  # Radial distortion coefficient
                'k2': 0.01,
                'p1': 0.0,   # Tangential distortion coefficient
                'p2': 0.0
            }
        
        h, w = image.shape[:2]
        
        # Camera matrix (assuming no intrinsic parameters available)
        fx = fy = max(w, h)  # Focal length
        cx, cy = w // 2, h // 2  # Principal point
        
        camera_matrix = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=np.float32)
        
        # Distortion coefficients
        dist_coeffs = np.array([distortion_params['k1'], distortion_params['k2'],
                               distortion_params['p1'], distortion_params['p2']], dtype=np.float32)
        
        # Correct distortion
        corrected = cv2.undistort(image.astype(np.uint8), camera_matrix, dist_coeffs)
        
        return corrected.astype(np.float32)
