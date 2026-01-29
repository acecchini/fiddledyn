# Welcome to FiddleDyn

**Structure-Aware Configuration for Fiddle and NeMo Run**

FiddleDyn extends [Fiddle](https://github.com/google/fiddle) and [NeMo Run](https://github.com/NVIDIA/nemo_run) with powerful features for configuration management:

## Key Features

- **CLI Overrides** - Deep nested values via dot notation
- **DAG References** - Share instances across files with `_id_`/`_ref_`
- **Partial Configs** - Deferred instantiation with `_partial_: true`
- **Callable References** - Pass any callable (class, function, method)
- **File Overrides** - Replace branches with `key=@file.yaml`
- **Round-Trip Safe** - Full serialization preserving all metadata

## Quick Example

```python
import fiddledyn as dyn
import fiddle as fdl

# Load configuration from YAML
config = dyn.parse_cli()

# Build the configured object
trainer = fdl.build(config)
```

```bash
# Use from command line with overrides
python main.py -f config.yaml model.lr=0.001 optimizer=@adam.yaml
```

## Getting Started

- [Installation](getting-started/installation.md) - Set up FiddleDyn
- [Quick Start](getting-started/quick-start.md) - Your first configuration
- [Basic Concepts](getting-started/basic-concepts.md) - Core terminology

## Documentation Structure

Browse the documentation using the sidebar to explore features, API reference, and examples.
