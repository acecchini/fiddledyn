# Installation

## Prerequisites

- Python 3.12 or higher
- pip or uv package manager

## Core Installation

To install FiddleDyn with Fiddle backend support:

```bash
pip install fiddledyn
```

## With NeMo Run Support

To use FiddleDyn with NeMo Run backend:

```bash
pip install fiddledyn[nemo]
```

This installs the optional `nemo_run` dependency, enabling the NEMO backend for configuration serialization.

## Development Installation

Clone the repository and install in development mode:

```bash
git clone https://github.com/altrove-ai/fiddledyn.git
cd fiddledyn
uv sync
```

Then run tests to verify the installation:

```bash
pytest
```

## Verifying Installation

To verify FiddleDyn is installed correctly:

```python
import fiddledyn as dyn
print(dyn.__version__)
```

You should see the version number printed without errors.
