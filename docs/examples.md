# Examples

Practical examples demonstrating FiddleDyn features.

## Basic Configuration

A simple example with a model and optimizer:

```yaml
# config.yaml
model:
  type: SimpleModel
  hidden_dim: 256
  dropout: 0.1

optimizer:
  type: Adam
  lr: 0.001
  betas: [0.9, 0.999]

batch_size: 32
num_epochs: 10
```

Load and use:

```python
import fiddledyn as dyn
import fiddle as fdl

config = dyn.parse_cli()
obj = fdl.build(config)

print(f"Learning rate: {obj.optimizer.lr}")
print(f"Model dimension: {obj.model.hidden_dim}")
```

Run with overrides:

```bash
python train.py -f config.yaml model.hidden_dim=512 optimizer.lr=0.01
```

## Multi-File Configuration

Organize large projects with multiple files.

**Directory structure:**

```
configs/
├── base.yaml
├── models/
│   ├── small.yaml
│   └── large.yaml
├── optimizers/
│   ├── adam.yaml
│   └── sgd.yaml
└── datasets/
    ├── mnist.yaml
    └── cifar10.yaml
```

**configs/base.yaml:**

```yaml
model: {}  # Will be overridden
optimizer: {}  # Will be overridden
dataset: {}  # Will be overridden
num_epochs: 100
```

**configs/models/large.yaml:**

```yaml
type: ResNet
depth: 152
width_multiplier: 2
```

**configs/optimizers/adam.yaml:**

```yaml
type: Adam
lr: 0.001
weight_decay: 0.0001
```

Run with different combinations:

```bash
# Small model with SGD
python train.py -f configs/base.yaml \
  model=@configs/models/small.yaml \
  optimizer=@configs/optimizers/sgd.yaml

# Large model with Adam
python train.py -f configs/base.yaml \
  model=@configs/models/large.yaml \
  optimizer=@configs/optimizers/adam.yaml
```

## Shared Components with DAG References

Define a reusable component:

```yaml
# configs/shared/encoder.yaml
_id_: shared_encoder
type: TransformerEncoder
hidden_dim: 512
num_layers: 6
num_heads: 8
```

Use it in multiple places:

```yaml
# configs/model.yaml
encoder:
  _ref_: shared_encoder

decoder:
  _ref_: shared_encoder  # Same instance!

projection:
  input_dim: 512  # From encoder
```

Load with context:

```python
import fiddledyn as dyn

ctx = dyn.ParserContext()
config = dyn.load_yaml("configs/model.yaml", ctx=ctx)
# encoder and decoder now share the same object
```

## Partial Configurations for Flexibility

Define model factories:

```yaml
# configs/models/factory.yaml
factory:
  _partial_: true
  type: TransformerModel
  hidden_dim: 512
  num_layers: 6
```

Use with different input sizes:

```python
import fiddledyn as dyn
import fiddle as fdl

config = dyn.load_yaml("configs/models/factory.yaml")
model_fn = fdl.build(config.factory)

# Create models with different input dimensions
small_model = model_fn(input_dim=128)
large_model = model_fn(input_dim=1024)
```

## Complex Training Configuration

A complete training example:

```yaml
# configs/train.yaml
data:
  train_split: 0.8
  batch_size: 32
  shuffle: true
  num_workers: 4

model:
  type: TransformerModel
  hidden_dim: 512
  num_layers: 6
  dropout: 0.1

optimizer:
  type: AdamW
  lr: 0.001
  weight_decay: 0.01

scheduler:
  type: CosineAnnealingLR
  T_max: 100
  eta_min: 1.0e-6

training:
  num_epochs: 100
  warmup_epochs: 5
  log_interval: 100
  save_interval: 1000

callbacks:
  - type: EarlyStopping
    monitor: val_loss
    patience: 10
  - type: ModelCheckpoint
    dirpath: ./checkpoints
```

Load and train:

```python
import fiddledyn as dyn
import fiddle as fdl

config = dyn.parse_cli()
cfg = fdl.build(config)

# Access config values
train_loader = create_dataloader(**cfg.data)
model = create_model(**cfg.model)
optimizer = create_optimizer(model.parameters(), **cfg.optimizer)
scheduler = create_scheduler(optimizer, **cfg.scheduler)

# Train with your framework
for epoch in range(cfg.training.num_epochs):
    # Your training loop here
    pass
```

Run with different configurations:

```bash
# Default configuration
python train.py -f configs/train.yaml

# Quick experiment with smaller model
python train.py -f configs/train.yaml model.hidden_dim=256

# Production run with larger batch size
python train.py -f configs/train.yaml data.batch_size=128
```

## See Also

- [Quick Start](getting-started/quick-start.md)
- [Features](features/cli-overrides.md) - Learn more about each feature
- [API Reference](api-reference/core.md) - Detailed API documentation
