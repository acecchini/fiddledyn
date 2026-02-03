# Basic Concepts

Understand the core terminology and concepts in FiddleDyn.

## Configuration

A **configuration** is a YAML or Python structure that defines how to instantiate objects. It contains parameter values, references to other configurations, and metadata about partial instantiation.

## Fiddle

FiddleDyn is built on top of [Fiddle](https://github.com/google/fiddle), Google's framework for configuration management. Fiddle provides:

- **Config objects** - Declarative representations of function/class calls
- **Build** - Convert configs into actual objects
- **Serialization** - Convert configs to/from various formats

## ParserContext

A context object that tracks state during parsing:

```python
ctx = dyn.ParserContext()
```

It stores:
- **Registry** - Key-value pairs of placeholder values
- **References** - DAG references and IDs for shared instances

## Placeholders

Placeholders are values to be filled later. Use the `@` symbol:

```yaml
layer_size: 256
model:
  hidden_dim: $layer_size  # Reference to layer_size
```

Resolve with:

```python
dyn.resolve_placeholders(config, ctx.registry)
```

## Partial Configurations

A **partial configuration** is one that's not fully instantiated. Mark with `_partial_: true`:

```yaml
model:
  _partial_: true
  _target_: MyModel
  dim: 256
```

Building returns a partial function, not the actual object:

```python
partial_fn = fdl.build(config)  # Returns partial function
obj = partial_fn(x, y)  # Call it later with additional args
```

## DAG References

Use global DAG references to share instances across files:

```yaml
# encoder.yaml
_id_: shared_encoder
encoder:
  dim: 256
  layers: 4

# model.yaml
encoder: 
  _ref_: shared_encoder  # Reference the shared encoder
decoder:
  similar_to_encoder: true
```

## Backends

FiddleDyn supports multiple serialization backends:

- **FIDDLE** - Native Fiddle format
- **NEMO** - NeMo Run format (requires `nemo_run` package)

Specify the backend when serializing:

```python
dyn.serialize(config, backend=dyn.Backend.FIDDLE)
```
