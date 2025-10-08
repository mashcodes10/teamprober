"""
Main entry point for the Disaster Response Survivor Detection System.
"""

import click
import asyncio
from pathlib import Path
from typing import Optional

from .preprocessing.image_processor import ImageProcessor
from .analysis.heatmap_generator import HeatmapGenerator
from .visualization.heatmap_visualizer import HeatmapVisualizer
from .utils.config import Config
from .utils.logger import get_logger

logger = get_logger(__name__)


@click.command()
@click.option(
    "--input_path", 
    "-i", 
    type=click.Path(exists=True), 
    help="Path to input images (file or directory)"
)
@click.option(
    "--output_path", 
    "-o", 
    type=click.Path(), 
    default="./output", 
    help="Path to save output heatmaps"
)
@click.option(
    "--config", 
    "-c", 
    type=click.Path(exists=True), 
    help="Path to configuration file"
)
@click.option(
    "--stream", 
    is_flag=True, 
    help="Enable streaming mode for real-time processing"
)
@click.option(
    "--input_source", 
    help="Input source for streaming mode (file path, URL, or camera index)"
)
@click.option(
    "--real_time", 
    is_flag=True, 
    help="Enable real-time processing with minimal latency"
)
@click.option(
    "--model_path", 
    help="Path to pre-trained model weights"
)
@click.option(
    "--device", 
    type=click.Choice(["cpu", "cuda", "mps"]), 
    default="cpu", 
    help="Device to run inference on"
)
@click.option(
    "--verbose", 
    "-v", 
    is_flag=True, 
    help="Enable verbose logging"
)
def cli(
    input_path: Optional[str],
    output_path: str,
    config: Optional[str],
    stream: bool,
    input_source: Optional[str],
    real_time: bool,
    model_path: Optional[str],
    device: str,
    verbose: bool,
):
    """
    Disaster Response Survivor Detection System CLI.
    
    Processes aerial images to generate priority heatmaps for likely survivor zones.
    """
    # Set up logging
    if verbose:
        import logging
        logging.basicConfig(level=logging.DEBUG)
    
    # Load configuration
    cfg = Config.load(config) if config else Config()
    
    # Override config with CLI arguments
    if model_path:
        cfg.model_path = model_path
    if device:
        cfg.device = device
    if real_time:
        cfg.real_time = real_time
    
    # Run the main processing
    if stream:
        asyncio.run(run_streaming_mode(cfg, input_source, output_path))
    else:
        run_batch_mode(cfg, input_path, output_path)


def run_batch_mode(cfg: Config, input_path: Optional[str], output_path: str):
    """Run batch processing mode."""
    if not input_path:
        click.echo("Error: Input path is required for batch mode")
        return
    
    logger.info(f"Starting batch processing: {input_path} -> {output_path}")
    
    # Initialize components
    image_processor = ImageProcessor(cfg)
    heatmap_generator = HeatmapGenerator(cfg)
    visualizer = HeatmapVisualizer(cfg)
    
    # Process images
    input_path = Path(input_path)
    output_path = Path(output_path)
    output_path.mkdir(parents=True, exist_ok=True)
    
    if input_path.is_file():
        process_single_image(image_processor, heatmap_generator, visualizer, 
                           input_path, output_path)
    else:
        process_directory(image_processor, heatmap_generator, visualizer, 
                        input_path, output_path)


def process_single_image(image_processor, heatmap_generator, visualizer, 
                        input_path: Path, output_path: Path):
    """Process a single image."""
    logger.info(f"Processing image: {input_path}")
    
    # Load and preprocess image
    image = image_processor.load_image(input_path)
    processed_image = image_processor.preprocess(image)
    
    # Generate heatmap
    heatmap_data = heatmap_generator.generate(processed_image)
    
    # Visualize and save
    output_file = output_path / f"{input_path.stem}_heatmap.png"
    visualizer.save_heatmap(heatmap_data, output_file)
    
    logger.info(f"Heatmap saved: {output_file}")


def process_directory(image_processor, heatmap_generator, visualizer, 
                     input_path: Path, output_path: Path):
    """Process all images in a directory."""
    image_extensions = {'.jpg', '.jpeg', '.png', '.tiff', '.tif', '.bmp'}
    image_files = [f for f in input_path.iterdir() 
                   if f.suffix.lower() in image_extensions]
    
    logger.info(f"Found {len(image_files)} images to process")
    
    for image_file in image_files:
        try:
            process_single_image(image_processor, heatmap_generator, visualizer,
                               image_file, output_path)
        except Exception as e:
            logger.error(f"Error processing {image_file}: {e}")


async def run_streaming_mode(cfg: Config, input_source: Optional[str], output_path: str):
    """Run streaming processing mode."""
    logger.info("Starting streaming mode")
    
    # Initialize components
    image_processor = ImageProcessor(cfg)
    heatmap_generator = HeatmapGenerator(cfg)
    visualizer = HeatmapVisualizer(cfg)
    
    # Set up streaming source
    if not input_source:
        input_source = "0"  # Default to camera
    
    # TODO: Implement streaming processing
    logger.info("Streaming mode not yet implemented")
    click.echo("Streaming mode is not yet implemented. Use batch mode for now.")


if __name__ == "__main__":
    cli()
