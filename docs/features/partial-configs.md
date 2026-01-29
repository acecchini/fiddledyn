# Partial Configurations

Defer object instantiation by using partial configurations.

## What is a Partial Config?

A **partial configuration** specifies how to create an object, but doesn't actually create it. When built, it returns a callable (partial function) that you can invoke later with additional arguments.

## Basic Usage

Mark a configuration as partial with `_partial_: true`:

```yaml
model:
  _partial_: true
  type: MyModel
  hidden_dim: 256
```

Build it:

```python
import fiddledyn as dyn
import fiddle as fdl

config = dyn.load_yaml("config.yaml")
partial_fn = fdl.build(config)

# partial_fn is now a callable function
# Call it later with additional arguments
model = partial_fn(input_size=10)
```

## Real-World Example

Define a model factory:

```yaml
# configs/models/transformer.yaml
model:
  _partial_: true
  _target_: TransformerModel
  hidden_dim: 512
  num_layers: 6
  num_heads: 8
  dropout: 0.1
```

Use it to create models with different input sizes:

```python
import fiddledyn as dyn
import fiddle as fdl

config = dyn.load_yaml("configs/models/transformer.yaml")
model_factory = fdl.build(config.model)

# Create model for different input sizes
small_model = model_factory(input_dim=128)
large_model = model_factory(input_dim=1024)
```

## Partial with Positional Arguments

Use `_args_` to specify positional arguments that should be passed when the partial is called:

```yaml
optimizer:
  _partial_: true
  _target_: torch.optim.Adam
  _args_:
    - lr: 0.001
      betas: [0.9, 0.999]
```

When called later:

```python
optimizer = fdl.build(config.optimizer)
# optimizer now expects the parameters argument
actual_optimizer = optimizer(model.parameters())
```

## Nested Partials

You can nest partial configurations:

```yaml
training:
  model:
    _partial_: true
    type: MyModel
    dim: 256
  
  optimizer:
    _partial_: true
    type: Adam
    lr: 0.001
```

When built, both return partials:

```python
config = dyn.load_yaml("config.yaml")
training = fdl.build(config.training)

# Both are partials
model = training.model(...)
optimizer = training.optimizer(...)
```

## Use Cases

### 1. Data Loading

Create data loaders with variable batch sizes:

```yaml
data:
  _partial_: true
  type: DataLoader
  dataset: $dataset_config
  num_workers: 4
  shuffle: true
```

```python
data_loader_fn = fdl.build(config.data)
train_loader = data_loader_fn(batch_size=32)
val_loader = data_loader_fn(batch_size=128)
```

### 2. Model Architecture

Create model factories for different input dimensions:

```yaml
encoder:
  _partial_: true
  type: TransformerEncoder
  hidden_dim: 512
  num_layers: 6
```

### 3. Deferred Initialization

Initialize components that depend on runtime information:

```python
# Config specifies the structure
config = dyn.load_yaml("config.yaml")

# Get partial function
create_model = fdl.build(config.model)

# Initialize with runtime information
model = create_model(vocab_size=10000)
```

## Benefits

- **Flexibility** - Delay decisions until runtime
- **Reusability** - Use the same config for different scenarios
- **Type Safety** - Maintain type information through the partial
- **Composition** - Easily combine partial configs

## See Also

- [Basic Concepts](../getting-started/basic-concepts.md)
- [Quick Start](../getting-started/quick-start.md)
