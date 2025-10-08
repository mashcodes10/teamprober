# Multi-stage Dockerfile for Disaster Response Survivor Detection System

# Build stage
FROM python:3.9-slim as builder

# Set working directory
WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y \
    build-essential \
    cmake \
    libopencv-dev \
    libgdal-dev \
    gdal-bin \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements first for better caching
COPY requirements.txt .
RUN pip install --no-cache-dir --user -r requirements.txt

# Production stage
FROM python:3.9-slim

# Set working directory
WORKDIR /app

# Install runtime dependencies
RUN apt-get update && apt-get install -y \
    libopencv-dev \
    libgdal-dev \
    gdal-bin \
    libgfortran5 \
    && rm -rf /var/lib/apt/lists/*

# Copy Python packages from builder stage
COPY --from=builder /root/.local /root/.local

# Make sure scripts in .local are usable
ENV PATH=/root/.local/bin:$PATH

# Copy application code
COPY src/ ./src/
COPY config/ ./config/
COPY examples/ ./examples/
COPY setup.py .
COPY README.md .

# Install the package
RUN pip install -e .

# Create directories for data and output
RUN mkdir -p /app/data /app/output /app/logs

# Set environment variables
ENV PYTHONPATH=/app/src
ENV PYTHONUNBUFFERED=1

# Expose port for API (if implemented)
EXPOSE 8000

# Default command
CMD ["python", "examples/basic_usage.py"]

# Labels
LABEL maintainer="Your Name <your.email@example.com>"
LABEL description="Disaster Response Survivor Detection System"
LABEL version="0.1.0"
