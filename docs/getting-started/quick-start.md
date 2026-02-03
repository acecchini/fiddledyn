# Quick Start

Get up and running with FiddleDyn in 5 minutes.

## 1. Create a Configuration File

Create a `config.yaml` file:

```yaml
model:
  lr: 0.001
  encoder:
    dim: 256
    layers: 4

optimizer: adam
batch_size: 32
```

## 2. Load and Use Configuration

Create `main.py`:

```python
import fiddledyn as dyn
import fiddle as fdl

# Parse configuration (from file or CLI)
config = dyn.parse_cli()

# Build the configured object
trainer = fdl.build(config)
```

## 3. Run with CLI Overrides

```bash
# Use default config
python main.py -f config.yaml

# Override nested values
python main.py -f config.yaml model.lr=0.01 batch_size=64

# Use alternative config file
python main.py -f other_config.yaml
```

## 4. Using FiddleDyn Programmatically

```python
import fiddledyn as dyn

# Create a context for tracking references
ctx = dyn.ParserContext()

# Load YAML with context
config = dyn.load_yaml("config.yaml", ctx=ctx)

# Add registry values for placeholders
ctx.registry["size"] = 256

# Resolve any placeholders in the config
dyn.resolve_placeholders(config, ctx.registry)

# Build the final object
import fiddle as fdl
obj = fdl.build(config)
```

## Next Steps

- Learn about [Basic Concepts](basic-concepts.md)
- Explore [CLI Overrides](../features/cli-overrides.md)
- Check out the [API Reference](../api-reference/core.md)
