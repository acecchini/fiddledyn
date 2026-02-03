# DAG References

Share instances and configurations across multiple files using DAG references.

## Motivation

In complex systems, you often want to reuse the same component in multiple places. DAG references enable this pattern while maintaining clear data flow.

## Using DAG References

### Define a Reference

Use `_id_` to mark a configuration block as reusable:

```yaml
# encoders.yaml
_id_: transformer_encoder
type: TransformerEncoder
dim: 512
num_layers: 6
num_heads: 8
```

### Reference It Later

Use `_ref_` to point to a previously defined ID:

```yaml
# model.yaml
encoder:
  _ref_: transformer_encoder

decoder:
  _ref_: transformer_encoder  # Same instance!
```

Both `encoder` and `decoder` will point to the exact same object after building.

## Loading Multiple Files

When loading files with references, use a context to track IDs:

```python
import fiddledyn as dyn

ctx = dyn.ParserContext()

# Load files - they build up the registry
config1 = dyn.load_yaml("encoders.yaml", ctx=ctx)
config2 = dyn.load_yaml("model.yaml", ctx=ctx)

# Resolve references
dyn.resolve_placeholders(config2, ctx.registry)

import fiddle as fdl
model = fdl.build(config2)
```

## Nested IDs

You can define IDs at any nesting level:

```yaml
model:
  _id_: shared_model
  encoder:
    dim: 256
  decoder:
    dim: 256
```

Reference the entire sub-config:

```yaml
trainer:
  primary_model:
    _ref_: shared_model
  backup_model:
    _ref_: shared_model
```

## Practical Example: Multi-GPU Training

Define a single encoder configuration:

```yaml
# modules/encoder.yaml
_id_: main_encoder
type: TransformerEncoder
dim: 768
layers: 12
```

Use it in multiple models:

```yaml
# configs/model_a.yaml
encoder:
  _ref_: main_encoder
decoder:
  type: MLPDecoder
  input_dim: 768

# configs/model_b.yaml
encoder:
  _ref_: main_encoder  # Same encoder!
projection:
  input_dim: 768
```

## Benefits

- **Consistency** - Changes to the shared config apply everywhere
- **Memory Efficiency** - Shared instances use less memory
- **Clear Dependencies** - Easy to see which components are shared
- **Maintainability** - Single source of truth for shared components

## Advanced: Partial Sharing

Combine DAG references with partial configs:

```yaml
# base_model.yaml
_id_: base_model
_partial_: true
type: Model
encoder:
  dim: 256

# experiment.yaml
model:
  _ref_: base_model
  encoder:
    dim: 512  # Override for this instance
```

!!! note
    References are resolved at build time, not at parse time. This allows flexibility in how and when you use the referenced configurations.
