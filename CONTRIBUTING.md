# Contributing to Disaster Response Survivor Detection System

We welcome contributions to improve the disaster response survivor detection system! This document provides guidelines for contributing to the project.

## Getting Started

1. Fork the repository
2. Clone your fork: `git clone https://github.com/yourusername/prober.git`
3. Create a new branch: `git checkout -b feature/your-feature-name`
4. Install development dependencies: `pip install -e ".[dev]"`

## Development Setup

### Prerequisites

- Python 3.8 or higher
- Git
- CUDA (optional, for GPU acceleration)

### Installation

```bash
# Clone the repository
git clone https://github.com/yourusername/prober.git
cd prober

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -e ".[dev]"

# Install pre-commit hooks
pre-commit install
```

## Code Style

We follow PEP 8 and use the following tools for code quality:

- **Black** for code formatting
- **Flake8** for linting
- **MyPy** for type checking
- **Pre-commit** for automated checks

### Running Code Quality Checks

```bash
# Format code
black src/ tests/

# Run linting
flake8 src/ tests/

# Run type checking
mypy src/

# Run all checks
pre-commit run --all-files
```

## Testing

We use pytest for testing. Please ensure all new code includes appropriate tests.

### Running Tests

```bash
# Run all tests
pytest

# Run with coverage
pytest --cov=src/prober --cov-report=html

# Run specific test file
pytest tests/test_analysis.py

# Run with verbose output
pytest -v
```

### Writing Tests

- Place tests in the `tests/` directory
- Use descriptive test names
- Include both unit tests and integration tests
- Test edge cases and error conditions
- Aim for high test coverage (>80%)

## Documentation

### Code Documentation

- Use docstrings for all functions, classes, and modules
- Follow Google docstring format
- Include type hints for all function parameters and return values
- Add inline comments for complex logic

### Example Docstring

```python
def analyze_damage(self, image: np.ndarray) -> Dict[str, Any]:
    """
    Analyze building damage in the image.
    
    Args:
        image: Input aerial image (H, W, C)
        
    Returns:
        Dictionary containing damage analysis results with keys:
        - heatmap: Damage severity heatmap
        - confidence: Analysis confidence score
        - damaged_buildings: List of detected damaged buildings
        
    Raises:
        ValueError: If image format is not supported
        RuntimeError: If model inference fails
    """
```

## Pull Request Process

1. **Create a feature branch** from `main`
2. **Make your changes** following the coding standards
3. **Add tests** for new functionality
4. **Update documentation** if needed
5. **Run all checks** to ensure code quality
6. **Commit your changes** with descriptive commit messages
7. **Push to your fork** and create a pull request

### Commit Message Format

Use the following format for commit messages:

```
type(scope): brief description

Detailed description of changes (optional)

Fixes #issue_number (if applicable)
```

Types: `feat`, `fix`, `docs`, `style`, `refactor`, `test`, `chore`

Examples:
- `feat(analysis): add temporal analysis module`
- `fix(preprocessing): handle corrupted image files`
- `docs(readme): update installation instructions`

### Pull Request Template

When creating a pull request, please include:

- **Description**: What changes were made and why
- **Type of change**: Bug fix, new feature, documentation, etc.
- **Testing**: How the changes were tested
- **Checklist**: Ensure all items are completed

## Issue Reporting

When reporting issues, please include:

- **Description**: Clear description of the problem
- **Steps to reproduce**: Detailed steps to reproduce the issue
- **Expected behavior**: What should happen
- **Actual behavior**: What actually happens
- **Environment**: OS, Python version, package versions
- **Screenshots**: If applicable

## Feature Requests

For feature requests, please include:

- **Use case**: Why this feature would be useful
- **Proposed solution**: How you think it should work
- **Alternatives**: Other solutions you've considered
- **Additional context**: Any other relevant information

## Code Review Process

All pull requests require review before merging:

1. **Automated checks** must pass
2. **Code review** by at least one maintainer
3. **Testing** on different environments
4. **Documentation** updates if needed

## Development Guidelines

### Adding New Analysis Modules

1. Create new module in `src/prober/analysis/`
2. Implement the required interface methods
3. Add configuration options in `Config` class
4. Write comprehensive tests
5. Update documentation

### Adding New Visualization Features

1. Extend `HeatmapVisualizer` class
2. Add new visualization methods
3. Update configuration for new options
4. Add example usage in documentation

### Performance Considerations

- Use vectorized operations with NumPy
- Leverage GPU acceleration when available
- Implement efficient data structures
- Profile code for bottlenecks
- Add performance tests for critical paths

## Release Process

1. Update version numbers
2. Update CHANGELOG.md
3. Create release notes
4. Tag the release
5. Build and publish packages

## Community Guidelines

- Be respectful and inclusive
- Help others learn and grow
- Provide constructive feedback
- Follow the code of conduct
- Contribute to discussions and documentation

## Getting Help

- Check existing issues and discussions
- Ask questions in GitHub Discussions
- Join our community chat (if available)
- Contact maintainers directly for urgent issues

## License

By contributing to this project, you agree that your contributions will be licensed under the MIT License.

Thank you for contributing to the Disaster Response Survivor Detection System!
