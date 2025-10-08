"""
Logging utilities for disaster response survivor detection.
"""

import logging
import sys
from pathlib import Path
from typing import Optional
import json
from datetime import datetime


class JSONFormatter(logging.Formatter):
    """Custom JSON formatter for structured logging."""
    
    def format(self, record):
        log_entry = {
            'timestamp': datetime.utcnow().isoformat(),
            'level': record.levelname,
            'logger': record.name,
            'message': record.getMessage(),
            'module': record.module,
            'function': record.funcName,
            'line': record.lineno
        }
        
        # Add exception info if present
        if record.exc_info:
            log_entry['exception'] = self.formatException(record.exc_info)
        
        return json.dumps(log_entry)


def setup_logging(
    level: str = "INFO",
    log_file: Optional[str] = None,
    json_format: bool = False,
    log_dir: str = "logs"
) -> None:
    """
    Set up logging configuration.
    
    Args:
        level: Logging level (DEBUG, INFO, WARNING, ERROR, CRITICAL)
        log_file: Optional log file path
        json_format: Whether to use JSON formatting
        log_dir: Directory for log files
    """
    # Create log directory if it doesn't exist
    log_path = Path(log_dir)
    log_path.mkdir(exist_ok=True)
    
    # Configure root logger
    root_logger = logging.getLogger()
    root_logger.setLevel(getattr(logging, level.upper()))
    
    # Clear existing handlers
    root_logger.handlers.clear()
    
    # Create formatter
    if json_format:
        formatter = JSONFormatter()
    else:
        formatter = logging.Formatter(
            '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
            datefmt='%Y-%m-%d %H:%M:%S'
        )
    
    # Console handler
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(getattr(logging, level.upper()))
    console_handler.setFormatter(formatter)
    root_logger.addHandler(console_handler)
    
    # File handler
    if log_file:
        file_path = log_path / log_file
        file_handler = logging.FileHandler(file_path)
        file_handler.setLevel(getattr(logging, level.upper()))
        file_handler.setFormatter(formatter)
        root_logger.addHandler(file_handler)
    
    # Set specific logger levels
    logging.getLogger('matplotlib').setLevel(logging.WARNING)
    logging.getLogger('PIL').setLevel(logging.WARNING)
    logging.getLogger('urllib3').setLevel(logging.WARNING)


def get_logger(name: str) -> logging.Logger:
    """
    Get logger instance.
    
    Args:
        name: Logger name (usually __name__)
        
    Returns:
        Logger instance
    """
    return logging.getLogger(name)


class LoggerMixin:
    """Mixin class to add logging capabilities to any class."""
    
    @property
    def logger(self) -> logging.Logger:
        """Get logger for this class."""
        return get_logger(self.__class__.__name__)


class PerformanceLogger:
    """Logger for performance metrics and timing."""
    
    def __init__(self, logger: Optional[logging.Logger] = None):
        self.logger = logger or get_logger(__name__)
        self.metrics = {}
    
    def start_timer(self, operation: str) -> None:
        """Start timing an operation."""
        self.metrics[operation] = {
            'start_time': datetime.utcnow(),
            'end_time': None,
            'duration': None
        }
        self.logger.debug(f"Started timing: {operation}")
    
    def end_timer(self, operation: str) -> float:
        """End timing an operation and return duration."""
        if operation not in self.metrics:
            self.logger.warning(f"No timer found for operation: {operation}")
            return 0.0
        
        end_time = datetime.utcnow()
        start_time = self.metrics[operation]['start_time']
        duration = (end_time - start_time).total_seconds()
        
        self.metrics[operation]['end_time'] = end_time
        self.metrics[operation]['duration'] = duration
        
        self.logger.info(f"Operation '{operation}' completed in {duration:.3f} seconds")
        return duration
    
    def log_metric(self, name: str, value: float, unit: str = "") -> None:
        """Log a performance metric."""
        self.logger.info(f"Metric {name}: {value:.3f} {unit}")
        self.metrics[name] = value
    
    def get_summary(self) -> dict:
        """Get summary of all logged metrics."""
        return self.metrics.copy()


class StructuredLogger:
    """Logger for structured data logging."""
    
    def __init__(self, logger: Optional[logging.Logger] = None):
        self.logger = logger or get_logger(__name__)
    
    def log_analysis_result(self, result: dict) -> None:
        """Log analysis result in structured format."""
        self.logger.info("Analysis result", extra={'analysis_result': result})
    
    def log_heatmap_data(self, heatmap_data: dict) -> None:
        """Log heatmap data in structured format."""
        self.logger.info("Heatmap generated", extra={'heatmap_data': heatmap_data})
    
    def log_error_with_context(self, error: Exception, context: dict) -> None:
        """Log error with additional context."""
        self.logger.error(
            f"Error occurred: {str(error)}",
            extra={'error_context': context},
            exc_info=True
        )
