# Makefile for Disaster Response Survivor Detection System

.PHONY: help install install-dev test lint format clean build docs run-example

# Default target
help:
	@echo "Disaster Response Survivor Detection System"
	@echo "=========================================="
	@echo ""
	@echo "Available targets:"
	@echo "  install      Install the package"
	@echo "  install-dev  Install development dependencies"
	@echo "  test         Run tests"
	@echo "  lint         Run linting"
	@echo "  format       Format code"
	@echo "  clean        Clean build artifacts"
	@echo "  build        Build the package"
	@echo "  docs         Generate documentation"
	@echo "  run-example  Run basic usage example"
	@echo ""

# Installation
install:
	pip install -e .

install-dev:
	pip install -e ".[dev]"
	pre-commit install

# Testing
test:
	pytest tests/ -v --cov=src/prober --cov-report=html --cov-report=term

test-fast:
	pytest tests/ -v -x

# Code quality
lint:
	flake8 src/ tests/
	mypy src/

format:
	black src/ tests/
	isort src/ tests/

# Cleanup
clean:
	rm -rf build/
	rm -rf dist/
	rm -rf *.egg-info/
	rm -rf .pytest_cache/
	rm -rf .coverage
	rm -rf htmlcov/
	rm -rf logs/
	rm -rf output/
	find . -type d -name __pycache__ -exec rm -rf {} +
	find . -type f -name "*.pyc" -delete

# Build
build: clean
	python setup.py sdist bdist_wheel

# Documentation
docs:
	@echo "Documentation generation not yet implemented"

# Examples
run-example:
	python examples/basic_usage.py

run-batch-example:
	python examples/batch_processing.py --input_dir data/sample_images --output_dir output

# Development
dev-setup: install-dev
	@echo "Development environment setup complete"
	@echo "Run 'make test' to verify installation"

# CI/CD
ci-test: install-dev
	pytest tests/ --cov=src/prober --cov-report=xml --junitxml=test-results.xml

# Docker (if needed)
docker-build:
	docker build -t prober:latest .

docker-run:
	docker run -it --rm -v $(PWD)/data:/app/data -v $(PWD)/output:/app/output prober:latest

# Git hooks
pre-commit:
	pre-commit run --all-files

# Package management
update-deps:
	pip-compile requirements.in
	pip-compile requirements-dev.in

# Data preparation
prepare-data:
	mkdir -p data/sample_images
	@echo "Place sample disaster images in data/sample_images/"

# Quick start
quick-start: install prepare-data
	@echo "Quick start setup complete!"
	@echo "1. Place sample images in data/sample_images/"
	@echo "2. Run: make run-example"
	@echo "3. Check output/ directory for results"
