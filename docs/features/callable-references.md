# Callable References

Pass functions, classes, and other callables as configuration values.

## Motivation

Sometimes you need to pass a callable (function, class, method) as a configuration value, rather than the result of calling it. FiddleDyn makes this easy with the `_call_: false` syntax.

## Basic Usage

Mark callables with `_call_: false`:

```yaml
loss_fn:
  _call_: false
  _target_: torch.nn.CrossEntropyLoss
```

When built, this returns the class itself, not an instance:

```python
import fiddledyn as dyn
import fiddle as fdl

config = dyn.load_yaml("config.yaml")
obj = fdl.build(config)

# obj.loss_fn is the CrossEntropyLoss class, not an instance
loss = obj.loss_fn(reduction='mean')  # Call it yourself
```

## Examples

### Custom Loss Functions

```yaml
model:
  loss_fn:
    _call_: false
    _target_: my_module.CustomLoss
  metrics:
    - _call_: false
      _target_: sklearn.metrics.accuracy_score
    - _call_: false
      _target_: sklearn.metrics.f1_score
```

### Activation Functions

```yaml
layers:
  - type: Linear
    dim_out: 512
    activation:
      _call_: false
      _target_: torch.nn.ReLU
  
  - type: Linear
    dim_out: 256
    activation:
      _call_: false
      _target_: torch.nn.GELU
```

### Callbacks and Hooks

```yaml
training:
  callbacks:
    - _call_: false
      _target_: pytorch_lightning.callbacks.EarlyStopping
      monitor: val_loss
      patience: 10
    
    - _call_: false
      _target_: pytorch_lightning.callbacks.ModelCheckpoint
      dirpath: ./checkpoints
```

## Combined with Partial

Use `_call_: false` with partial configurations:

```yaml
optimizer_factory:
  _partial_: true
  _call_: false
  _target_: torch.optim.Adam
```

This returns the Adam class itself (not built or instantiated), which you can then use as a partial later.

## Use Cases

### 1. Pluggable Components

Allow users to provide custom implementations:

```python
import fiddledyn as dyn
import fiddle as fdl

config = dyn.load_yaml("config.yaml")
obj = fdl.build(config)

# User-provided loss function
my_loss = obj.loss_fn(weight=[1, 2, 3])
```

### 2. Callbacks and Hooks

Pass callbacks to frameworks:

```yaml
trainer:
  callbacks:
    - _call_: false
      _target_: my_callbacks.LoggingCallback
    - _call_: false
      _target_: my_callbacks.ValidateCallback
```

```python
config = dyn.load_yaml("config.yaml")
trainer_config = fdl.build(config.trainer)

# trainer_config.callbacks contains the callback classes
trainer = Trainer(**trainer_config)
```

### 3. Dynamic Function Selection

Choose behavior based on configuration:

```yaml
data_processing:
  preprocessor:
    _call_: false
    _target_: my_module.StandardScaler
  
  augmentation:
    _call_: false
    _target_: my_module.RandomAugmentation
```

```python
config = dyn.load_yaml("config.yaml")
processing = fdl.build(config.data_processing)

# Get the classes
preprocessor = processing.preprocessor()
augmenter = processing.augmentation(seed=42)
```

## Comparison: `_call_: true` vs `_call_: false`

| Setting | Returns | Use Case |
|---------|---------|----------|
| `_call_: true` (default) | Instance | You want the object immediately |
| `_call_: false` | Callable (class/function) | You want to call it yourself later |

## Type Hints

When using callable references, type hints help your IDE:

```python
from typing import Type, Callable
import torch.nn as nn

class Config:
    loss_fn: Type[nn.Module]  # The class itself
    activation: Callable[[torch.Tensor], torch.Tensor]  # Any callable
```

## See Also

- [Partial Configs](partial-configs.md)
- [Basic Concepts](../getting-started/basic-concepts.md)
