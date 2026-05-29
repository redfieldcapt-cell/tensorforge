# Contributing to TensorForge

Thank you for your interest!

## Development Setup

```bash
git clone https://github.com/redfieldcapt-cell/tensorforge.git
cd tensorforge
pip install -e ".[dev,serve]"
```

## Running Tests

```bash
pytest tests/ -v
```

## Code Style

We use `ruff` for linting:

```bash
ruff check tensorforge/
ruff format tensorforge/
```

## Pull Request Process

1. Fork the repo
2. Create a feature branch
3. Write tests for new functionality
4. Ensure all tests pass
5. Update documentation
6. Submit PR

## Architecture

See [docs/architecture.md](docs/architecture.md) for system overview.

## Questions?

Open a discussion on GitHub!
