"""
Basic usage example for the Disaster Response Survivor Detection System.
"""

import sys
from pathlib import Path

# Add src to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from prober import HeatmapGenerator, ImageProcessor, Config
from prober.utils.logger import setup_logging

def main():
    """Basic usage example."""
    # Set up logging
    setup_logging(level="INFO")
    
    # Load configuration
    config = Config.load("config/default.yaml")
    
    # Initialize components
    image_processor = ImageProcessor(config)
    heatmap_generator = HeatmapGenerator(config)
    
    # Example image path (replace with your image)
    image_path = "data/sample_disaster_image.jpg"
    
    if not Path(image_path).exists():
        print(f"Sample image not found at {image_path}")
        print("Please provide a valid image path")
        return
    
    try:
        # Load and preprocess image
        print("Loading and preprocessing image...")
        image = image_processor.load_image(image_path)
        processed_image = image_processor.preprocess(image)
        
        # Generate heatmap
        print("Generating priority heatmap...")
        heatmap_data = heatmap_generator.generate(processed_image)
        
        # Print results
        print(f"\nAnalysis Results:")
        print(f"  - Image shape: {heatmap_data['metadata']['image_shape']}")
        print(f"  - High priority zones: {len(heatmap_data['high_priority_zones'])}")
        print(f"  - Analysis weights: {heatmap_data['metadata']['analysis_weights']}")
        
        # Print top priority zones
        print(f"\nTop Priority Zones:")
        for i, zone in enumerate(heatmap_data['high_priority_zones'][:5]):
            print(f"  {i+1}. Zone {zone['id']}: Priority {zone['priority_score']:.3f}, Area {zone['area']} pixels")
        
        # Print explainable layer information
        explainable_layers = heatmap_data['explainable_layers']
        print(f"\nExplainable Layers:")
        for layer_name, layer_data in explainable_layers.items():
            confidence = layer_data.get('confidence', 0.0)
            print(f"  - {layer_name}: Confidence {confidence:.3f}")
        
        print("\nAnalysis completed successfully!")
        
    except Exception as e:
        print(f"Error during analysis: {e}")
        return

if __name__ == "__main__":
    main()
