# CLI Overrides

Modify configuration values from the command line without editing files.

## Basic Syntax

Use dot notation to specify nested values:

```bash
python main.py -f config.yaml key=value
```

## Nested Values

Access nested parameters with dots:

```bash
python main.py -f config.yaml model.encoder.dim=512
```

This modifies:

```yaml
model:
  encoder:
    dim: 512  # Changed from original value
```

## Type Inference

FiddleDyn automatically infers types from the original config:

```bash
# Original config has model.lr: 0.001 (float)
python main.py -f config.yaml model.lr=0.01

# Correctly parsed as float, not string
```

## Boolean Values

Use `true` or `false` for boolean values:

```bash
python main.py -f config.yaml model.use_dropout=true
```

## Lists and Collections

Specify list indices using bracket notation:

```bash
python main.py -f config.yaml model.layers.0=128
```

## File References

Replace entire sections with another configuration file using `@`:

```bash
python main.py -f config.yaml optimizer=@adam.yaml
```

This merges `adam.yaml` at the `optimizer` key.

## Multiple Overrides

Chain multiple overrides:

```bash
python main.py -f config.yaml \
  model.lr=0.01 \
  batch_size=64 \
  optimizer=@adam.yaml
```

## Practical Examples

### Change Learning Rate and Batch Size

```bash
python train.py -f configs/base.yaml model.lr=0.001 batch_size=128
```

### Use Alternative Optimizer

```bash
python train.py -f configs/base.yaml optimizer=@configs/optimizers/adam.yaml
```

### Experiment with Architecture

```bash
python train.py -f configs/base.yaml \
  model.encoder.dim=512 \
  model.encoder.layers=8 \
  model.decoder.dim=512
```

## CLI API Reference

See [CLI Documentation](../api-reference/cli.md) for programmatic usage.
