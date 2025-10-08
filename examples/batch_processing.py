"""
Batch processing example for multiple disaster images.
"""

import sys
from pathlib import Path
import time
from typing import List, Dict, Any

# Add src to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from prober import HeatmapGenerator, ImageProcessor, Config
from prober.visualization import HeatmapVisualizer
from prober.utils.logger import setup_logging, get_logger

logger = get_logger(__name__)

def process_image_batch(
    input_dir: str,
    output_dir: str,
    config_path: str = "config/default.yaml"
) -> List[Dict[str, Any]]:
    """
    Process a batch of images for survivor detection.
    
    Args:
        input_dir: Directory containing input images
        output_dir: Directory to save results
        config_path: Path to configuration file
        
    Returns:
        List of analysis results for each image
    """
    # Set up logging
    setup_logging(level="INFO")
    
    # Load configuration
    config = Config.load(config_path)
    
    # Initialize components
    image_processor = ImageProcessor(config)
    heatmap_generator = HeatmapGenerator(config)
    visualizer = HeatmapVisualizer(config)
    
    # Create output directory
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Find image files
    input_path = Path(input_dir)
    image_extensions = {'.jpg', '.jpeg', '.png', '.tiff', '.tif', '.bmp'}
    image_files = [f for f in input_path.iterdir() 
                   if f.suffix.lower() in image_extensions]
    
    if not image_files:
        logger.warning(f"No image files found in {input_dir}")
        return []
    
    logger.info(f"Found {len(image_files)} images to process")
    
    results = []
    
    for i, image_file in enumerate(image_files):
        try:
            logger.info(f"Processing image {i+1}/{len(image_files)}: {image_file.name}")
            start_time = time.time()
            
            # Load and preprocess image
            image = image_processor.load_image(image_file)
            processed_image = image_processor.preprocess(image)
            
            # Generate heatmap
            heatmap_data = heatmap_generator.generate(processed_image)
            
            # Save visualization
            output_file = output_path / f"{image_file.stem}_heatmap.png"
            visualizer.save_heatmap(heatmap_data, output_file)
            
            # Save statistics plot
            stats_file = output_path / f"{image_file.stem}_stats.png"
            visualizer.create_statistics_plot(heatmap_data, stats_file)
            
            # Calculate processing time
            processing_time = time.time() - start_time
            
            # Store results
            result = {
                'image_file': str(image_file),
                'output_file': str(output_file),
                'processing_time': processing_time,
                'high_priority_zones': len(heatmap_data['high_priority_zones']),
                'max_priority_score': max([zone['priority_score'] for zone in heatmap_data['high_priority_zones']]) 
                                   if heatmap_data['high_priority_zones'] else 0.0,
                'metadata': heatmap_data['metadata']
            }
            results.append(result)
            
            logger.info(f"Completed {image_file.name} in {processing_time:.2f}s")
            
        except Exception as e:
            logger.error(f"Error processing {image_file.name}: {e}")
            continue
    
    # Generate batch summary
    generate_batch_summary(results, output_path)
    
    logger.info(f"Batch processing completed. Processed {len(results)} images successfully")
    return results

def generate_batch_summary(results: List[Dict[str, Any]], output_path: Path):
    """Generate summary report for batch processing."""
    if not results:
        return
    
    # Calculate statistics
    total_images = len(results)
    total_time = sum(r['processing_time'] for r in results)
    avg_time = total_time / total_images
    
    total_zones = sum(r['high_priority_zones'] for r in results)
    avg_zones = total_zones / total_images
    
    max_priority = max(r['max_priority_score'] for r in results)
    avg_priority = sum(r['max_priority_score'] for r in results) / total_images
    
    # Create summary report
    summary_file = output_path / "batch_summary.txt"
    with open(summary_file, 'w') as f:
        f.write("Disaster Response Survivor Detection - Batch Processing Summary\n")
        f.write("=" * 60 + "\n\n")
        f.write(f"Total images processed: {total_images}\n")
        f.write(f"Total processing time: {total_time:.2f} seconds\n")
        f.write(f"Average processing time: {avg_time:.2f} seconds per image\n")
        f.write(f"Total high priority zones found: {total_zones}\n")
        f.write(f"Average zones per image: {avg_zones:.1f}\n")
        f.write(f"Highest priority score: {max_priority:.3f}\n")
        f.write(f"Average priority score: {avg_priority:.3f}\n\n")
        
        f.write("Individual Results:\n")
        f.write("-" * 40 + "\n")
        for i, result in enumerate(results, 1):
            f.write(f"{i:2d}. {Path(result['image_file']).name:<20} "
                   f"Zones: {result['high_priority_zones']:2d} "
                   f"Max Priority: {result['max_priority_score']:.3f} "
                   f"Time: {result['processing_time']:.2f}s\n")
    
    logger.info(f"Batch summary saved to {summary_file}")

def main():
    """Main function for batch processing example."""
    import argparse
    
    parser = argparse.ArgumentParser(description="Batch process disaster images")
    parser.add_argument("--input_dir", required=True, help="Input directory containing images")
    parser.add_argument("--output_dir", required=True, help="Output directory for results")
    parser.add_argument("--config", default="config/default.yaml", help="Configuration file path")
    
    args = parser.parse_args()
    
    # Process images
    results = process_image_batch(args.input_dir, args.output_dir, args.config)
    
    if results:
        print(f"\nBatch processing completed successfully!")
        print(f"Processed {len(results)} images")
        print(f"Results saved to: {args.output_dir}")
    else:
        print("No images were processed successfully")

if __name__ == "__main__":
    main()
