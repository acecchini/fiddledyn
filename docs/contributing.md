# Contributing

We welcome contributions to FiddleDyn! This guide will help you get started.

## Setting Up Development Environment

### Prerequisites

- Python 3.12+
- [uv](https://github.com/astral-sh/uv) package manager

### Install from Source

```bash
git clone https://github.com/altrove-ai/fiddledyn.git
cd fiddledyn
uv sync
```

This installs the project in editable mode with all development dependencies.

## Running Tests

Run the test suite:

```bash
pytest
```

Run with coverage:

```bash
pytest --cov=src/fiddledyn --cov-report=html
```

Run specific tests:

```bash
pytest tests/test_cli.py -v
```

## Code Quality

We use several tools to maintain code quality:

### Linting with Ruff

```bash
ruff check src/ tests/
```

Auto-fix issues:

```bash
ruff check --fix src/ tests/
```

### Type Checking with Pyright

```bash
pyright
```

## Documentation

Documentation is built with [MkDocs](https://www.mkdocs.org/) and the [Material theme](https://squidfunk.github.io/mkdocs-material/).

### Build Locally

```bash
pip install mkdocs mkdocs-material mkdocstrings
mkdocs serve
```

Visit `http://localhost:8000` to see the docs.

### Add New Documentation

1. Create a new `.md` file in the `docs/` directory
2. Update `mkdocs.yml` to include the new page in the navigation
3. Write your documentation using Markdown
4. Run `mkdocs serve` to preview

## Development Workflow

1. Create a feature branch:
   ```bash
   git checkout -b feature/your-feature-name
   ```

2. Make your changes and add tests

3. Run tests and code quality checks:
   ```bash
   pytest
   ruff check --fix src/ tests/
   pyright
   ```

4. Commit your changes:
   ```bash
   git add .
   git commit -m "Add descriptive commit message"
   ```

5. Push to your fork and open a pull request

## Project Structure

```
fiddledyn/
├── src/fiddledyn/          # Main source code
│   ├── core/               # Core classes (ParserContext, Reference, etc.)
│   ├── parsing/            # YAML parsing logic
│   ├── resolution/         # Placeholder resolution
│   ├── serialization/      # Serialization to different backends
│   ├── cli.py              # Command-line interface
│   ├── io.py               # File I/O functions
│   └── utils.py            # Utility functions
├── tests/                  # Test suite
├── docs/                   # Documentation source
├── pyproject.toml          # Project configuration
├── ruff.toml               # Ruff configuration
└── README.md               # Project README
```

## Key Concepts

Before contributing, familiarize yourself with these concepts:

- **ParserContext** - Tracks state during parsing (registry, references)
- **Reference** - DAG reference with `_id_` and `_ref_`
- **Placeholder** - Unresolved value marked with `$`
- **Partial** - Configuration marked with `_partial_: true`
- **CLI Overrides** - Modifications via command-line arguments

See [Basic Concepts](../getting-started/basic-concepts.md) for more details.

## Reporting Issues

Found a bug? Please open an issue on GitHub with:

- Clear description of the problem
- Steps to reproduce
- Expected vs actual behavior
- Python version and environment

## Asking Questions

Have a question? 

- Check the [documentation](https://github.com/altrove-ai/fiddledyn)
- Search existing issues
- Open a new discussion on GitHub

## Code of Conduct

Please be respectful and constructive in all interactions. We aim to maintain a welcoming and inclusive community.

## License

By contributing, you agree that your contributions will be licensed under the project's license.

## Questions?

Feel free to open an issue or start a discussion on GitHub. We're happy to help!
