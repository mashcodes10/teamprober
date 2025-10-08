"""
Heatmap visualization module for disaster response survivor detection.
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.patches import Rectangle
import seaborn as sns
from typing import Dict, Any, List, Optional, Tuple
from pathlib import Path
import cv2

from ..utils.config import Config
from ..utils.logger import get_logger

logger = get_logger(__name__)


class HeatmapVisualizer:
    """
    Visualizes priority heatmaps and explainable layers.
    """
    
    def __init__(self, config: Config):
        self.config = config
        
        # Visualization parameters
        self.colormap = config.get('visualization.colormap', 'hot')
        self.alpha = config.get('visualization.alpha', 0.7)
        self.dpi = config.get('visualization.dpi', 300)
        self.figsize = config.get('visualization.figsize', (12, 8))
        
        # Color schemes for different analysis types
        self.color_schemes = {
            'damage': 'Reds',
            'accessibility': 'Blues', 
            'human_presence': 'Greens',
            'temporal': 'Purples',
            'priority': 'hot'
        }
        
        logger.info("HeatmapVisualizer initialized")
    
    def save_heatmap(self, heatmap_data: Dict[str, Any], output_path: Path) -> None:
        """
        Save heatmap visualization to file.
        
        Args:
            heatmap_data: Dictionary containing heatmap data
            output_path: Path to save the visualization
        """
        logger.info(f"Saving heatmap visualization to {output_path}")
        
        # Create figure with subplots
        fig, axes = plt.subplots(2, 3, figsize=self.figsize, dpi=self.dpi)
        fig.suptitle('Disaster Response Survivor Detection Analysis', fontsize=16, fontweight='bold')
        
        # Main priority heatmap
        self._plot_priority_heatmap(heatmap_data, axes[0, 0])
        
        # Explainable layers
        explainable_layers = heatmap_data.get('explainable_layers', {})
        
        # Damage layer
        if 'damage_layer' in explainable_layers:
            self._plot_explainable_layer(
                explainable_layers['damage_layer'], 
                axes[0, 1], 
                'Building Damage Assessment',
                'damage'
            )
        
        # Accessibility layer
        if 'accessibility_layer' in explainable_layers:
            self._plot_explainable_layer(
                explainable_layers['accessibility_layer'],
                axes[0, 2],
                'Accessibility Analysis', 
                'accessibility'
            )
        
        # Human presence layer
        if 'human_presence_layer' in explainable_layers:
            self._plot_explainable_layer(
                explainable_layers['human_presence_layer'],
                axes[1, 0],
                'Human Presence Detection',
                'human_presence'
            )
        
        # Temporal layer
        if 'temporal_layer' in explainable_layers:
            self._plot_explainable_layer(
                explainable_layers['temporal_layer'],
                axes[1, 1],
                'Temporal Analysis',
                'temporal'
            )
        
        # High priority zones
        self._plot_priority_zones(heatmap_data, axes[1, 2])
        
        # Adjust layout and save
        plt.tight_layout()
        plt.savefig(output_path, dpi=self.dpi, bbox_inches='tight')
        plt.close()
        
        logger.info(f"Heatmap visualization saved to {output_path}")
    
    def _plot_priority_heatmap(self, heatmap_data: Dict[str, Any], ax: plt.Axes) -> None:
        """Plot the main priority heatmap."""
        priority_heatmap = heatmap_data['priority_heatmap']
        
        im = ax.imshow(priority_heatmap, cmap=self.colormap, alpha=self.alpha)
        ax.set_title('Priority Heatmap\n(Survivor Likelihood)', fontweight='bold')
        ax.set_xlabel('X Coordinate')
        ax.set_ylabel('Y Coordinate')
        
        # Add colorbar
        cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        cbar.set_label('Priority Score', rotation=270, labelpad=15)
        
        # Add high priority zones overlay
        high_priority_zones = heatmap_data.get('high_priority_zones', [])
        for zone in high_priority_zones[:5]:  # Show top 5 zones
            bbox = zone['bbox']
            rect = Rectangle(
                (bbox[0], bbox[1]), 
                bbox[2] - bbox[0], 
                bbox[3] - bbox[1],
                linewidth=2, 
                edgecolor='yellow', 
                facecolor='none'
            )
            ax.add_patch(rect)
            
            # Add zone ID
            center = zone['center']
            ax.text(center[1], center[0], f"Z{zone['id']}", 
                   ha='center', va='center', color='yellow', fontweight='bold')
    
    def _plot_explainable_layer(self, layer_data: Dict[str, Any], ax: plt.Axes, 
                               title: str, layer_type: str) -> None:
        """Plot an explainable layer."""
        heatmap = layer_data['heatmap']
        confidence = layer_data.get('confidence', 0.0)
        
        colormap = self.color_schemes.get(layer_type, 'viridis')
        im = ax.imshow(heatmap, cmap=colormap, alpha=self.alpha)
        ax.set_title(f'{title}\n(Confidence: {confidence:.2f})')
        ax.set_xlabel('X Coordinate')
        ax.set_ylabel('Y Coordinate')
        
        # Add colorbar
        cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        cbar.set_label('Score', rotation=270, labelpad=15)
        
        # Add specific annotations based on layer type
        if layer_type == 'damage' and 'damage_types' in layer_data:
            self._add_damage_annotations(ax, layer_data['damage_types'])
        elif layer_type == 'human_presence' and 'detected_objects' in layer_data:
            self._add_object_annotations(ax, layer_data['detected_objects'])
        elif layer_type == 'accessibility' and 'obstacles' in layer_data:
            self._add_obstacle_annotations(ax, layer_data['obstacles'])
    
    def _plot_priority_zones(self, heatmap_data: Dict[str, Any], ax: plt.Axes) -> None:
        """Plot high priority zones summary."""
        high_priority_zones = heatmap_data.get('high_priority_zones', [])
        
        if not high_priority_zones:
            ax.text(0.5, 0.5, 'No high priority zones found', 
                   ha='center', va='center', transform=ax.transAxes)
            ax.set_title('High Priority Zones')
            return
        
        # Create bar chart of priority scores
        zone_ids = [f"Zone {zone['id']}" for zone in high_priority_zones[:10]]  # Top 10
        scores = [zone['priority_score'] for zone in high_priority_zones[:10]]
        
        bars = ax.bar(range(len(zone_ids)), scores, color='red', alpha=0.7)
        ax.set_title('Top Priority Zones')
        ax.set_xlabel('Zone ID')
        ax.set_ylabel('Priority Score')
        ax.set_xticks(range(len(zone_ids)))
        ax.set_xticklabels(zone_ids, rotation=45)
        
        # Add value labels on bars
        for bar, score in zip(bars, scores):
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                   f'{score:.3f}', ha='center', va='bottom')
    
    def _add_damage_annotations(self, ax: plt.Axes, damage_types: List[str]) -> None:
        """Add damage type annotations."""
        unique_types = list(set(damage_types))
        legend_elements = []
        
        for i, damage_type in enumerate(unique_types):
            color = plt.cm.Reds(i / len(unique_types))
            legend_elements.append(plt.Rectangle((0, 0), 1, 1, facecolor=color, 
                                               label=damage_type.replace('_', ' ').title()))
        
        ax.legend(handles=legend_elements, loc='upper right', fontsize=8)
    
    def _add_object_annotations(self, ax: plt.Axes, detected_objects: List[Dict[str, Any]]) -> None:
        """Add detected object annotations."""
        for obj in detected_objects[:5]:  # Show top 5 objects
            center = obj['center']
            ax.plot(center[1], center[0], 'o', color='green', markersize=8)
            ax.text(center[1], center[0] - 10, obj['class'], 
                   ha='center', va='top', color='green', fontweight='bold')
    
    def _add_obstacle_annotations(self, ax: plt.Axes, obstacles: List[Dict[str, Any]]) -> None:
        """Add obstacle annotations."""
        for obstacle in obstacles[:10]:  # Show top 10 obstacles
            bbox = obstacle['bbox']
            rect = Rectangle(
                (bbox[0], bbox[1]), 
                bbox[2] - bbox[0], 
                bbox[3] - bbox[1],
                linewidth=1, 
                edgecolor='blue', 
                facecolor='none',
                alpha=0.5
            )
            ax.add_patch(rect)
    
    def create_comparison_plot(self, heatmap_data_list: List[Dict[str, Any]], 
                             output_path: Path) -> None:
        """
        Create comparison plot of multiple heatmaps.
        
        Args:
            heatmap_data_list: List of heatmap data dictionaries
            output_path: Path to save the comparison plot
        """
        logger.info(f"Creating comparison plot with {len(heatmap_data_list)} heatmaps")
        
        n_heatmaps = len(heatmap_data_list)
        fig, axes = plt.subplots(1, n_heatmaps, figsize=(4 * n_heatmaps, 4), dpi=self.dpi)
        
        if n_heatmaps == 1:
            axes = [axes]
        
        for i, heatmap_data in enumerate(heatmap_data_list):
            priority_heatmap = heatmap_data['priority_heatmap']
            
            im = axes[i].imshow(priority_heatmap, cmap=self.colormap, alpha=self.alpha)
            axes[i].set_title(f'Analysis {i+1}')
            axes[i].set_xlabel('X Coordinate')
            axes[i].set_ylabel('Y Coordinate')
            
            # Add colorbar
            plt.colorbar(im, ax=axes[i], fraction=0.046, pad=0.04)
        
        plt.tight_layout()
        plt.savefig(output_path, dpi=self.dpi, bbox_inches='tight')
        plt.close()
        
        logger.info(f"Comparison plot saved to {output_path}")
    
    def create_animated_heatmap(self, heatmap_sequence: List[Dict[str, Any]], 
                               output_path: Path, fps: int = 2) -> None:
        """
        Create animated heatmap from sequence of heatmap data.
        
        Args:
            heatmap_sequence: List of heatmap data dictionaries over time
            output_path: Path to save the animated heatmap
            fps: Frames per second for animation
        """
        logger.info(f"Creating animated heatmap with {len(heatmap_sequence)} frames")
        
        from matplotlib.animation import FuncAnimation
        
        fig, ax = plt.subplots(figsize=(8, 6), dpi=self.dpi)
        
        def animate(frame):
            ax.clear()
            heatmap_data = heatmap_sequence[frame]
            priority_heatmap = heatmap_data['priority_heatmap']
            
            im = ax.imshow(priority_heatmap, cmap=self.colormap, alpha=self.alpha)
            ax.set_title(f'Priority Heatmap - Frame {frame+1}')
            ax.set_xlabel('X Coordinate')
            ax.set_ylabel('Y Coordinate')
            
            return [im]
        
        anim = FuncAnimation(fig, animate, frames=len(heatmap_sequence), 
                           interval=1000//fps, blit=True, repeat=True)
        
        # Save as GIF
        anim.save(output_path, writer='pillow', fps=fps)
        plt.close()
        
        logger.info(f"Animated heatmap saved to {output_path}")
    
    def create_statistics_plot(self, heatmap_data: Dict[str, Any], 
                              output_path: Path) -> None:
        """
        Create statistics plot for heatmap analysis.
        
        Args:
            heatmap_data: Dictionary containing heatmap data
            output_path: Path to save the statistics plot
        """
        logger.info("Creating statistics plot")
        
        fig, axes = plt.subplots(2, 2, figsize=(12, 8), dpi=self.dpi)
        fig.suptitle('Heatmap Analysis Statistics', fontsize=16, fontweight='bold')
        
        # Priority score distribution
        priority_heatmap = heatmap_data['priority_heatmap']
        axes[0, 0].hist(priority_heatmap.flatten(), bins=50, alpha=0.7, color='red')
        axes[0, 0].set_title('Priority Score Distribution')
        axes[0, 0].set_xlabel('Priority Score')
        axes[0, 0].set_ylabel('Frequency')
        
        # High priority zones by area
        high_priority_zones = heatmap_data.get('high_priority_zones', [])
        if high_priority_zones:
            areas = [zone['area'] for zone in high_priority_zones]
            scores = [zone['priority_score'] for zone in high_priority_zones]
            
            scatter = axes[0, 1].scatter(areas, scores, alpha=0.7, c=scores, cmap='hot')
            axes[0, 1].set_title('Zone Area vs Priority Score')
            axes[0, 1].set_xlabel('Area (pixels)')
            axes[0, 1].set_ylabel('Priority Score')
            plt.colorbar(scatter, ax=axes[0, 1])
        
        # Explainable layer confidence scores
        explainable_layers = heatmap_data.get('explainable_layers', {})
        layer_names = []
        confidences = []
        
        for layer_name, layer_data in explainable_layers.items():
            if 'confidence' in layer_data:
                layer_names.append(layer_name.replace('_layer', '').title())
                confidences.append(layer_data['confidence'])
        
        if layer_names:
            bars = axes[1, 0].bar(layer_names, confidences, alpha=0.7)
            axes[1, 0].set_title('Analysis Layer Confidence')
            axes[1, 0].set_ylabel('Confidence Score')
            axes[1, 0].tick_params(axis='x', rotation=45)
            
            # Add value labels on bars
            for bar, conf in zip(bars, confidences):
                height = bar.get_height()
                axes[1, 0].text(bar.get_x() + bar.get_width()/2., height + 0.01,
                               f'{conf:.3f}', ha='center', va='bottom')
        
        # Coverage statistics
        metadata = heatmap_data.get('metadata', {})
        analysis_weights = metadata.get('analysis_weights', {})
        
        if analysis_weights:
            weight_names = list(analysis_weights.keys())
            weight_values = list(analysis_weights.values())
            
            wedges, texts, autotexts = axes[1, 1].pie(weight_values, labels=weight_names, 
                                                     autopct='%1.1f%%', startangle=90)
            axes[1, 1].set_title('Analysis Weight Distribution')
        
        plt.tight_layout()
        plt.savefig(output_path, dpi=self.dpi, bbox_inches='tight')
        plt.close()
        
        logger.info(f"Statistics plot saved to {output_path}")
