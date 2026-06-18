# Contributing to llm-router

## Development Setup

```bash
git clone https://github.com/yourusername/llm-router.git
cd llm-router
python -m venv .venv
source .venv/bin/activate
pip install -e ".[redis,dev]"
```

## Running Tests

```bash
make test        # Run tests
make test-cov    # Run tests with coverage
make lint        # Lint code
make typecheck   # Type check
make check       # Run all checks
```

## Code Style

This project uses:
- **ruff** for linting and formatting
- **mypy** for type checking (strict mode)
- **pytest** for testing

## Pull Request Process

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Run `make check` to ensure all checks pass
5. Submit a pull request

## Commit Messages

Use conventional commit format:
- `feat:` for new features
- `fix:` for bug fixes
- `docs:` for documentation changes
- `test:` for test changes
- `refactor:` for code refactoring
- `chore:` for maintenance tasks
