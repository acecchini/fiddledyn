# File Overrides

Replace entire configuration sections with alternative files.

## Basic Usage

Use the `@filename.yaml` syntax in CLI overrides:

```bash
python main.py -f config.yaml optimizer=@optimizers/adam.yaml
```

This replaces the `optimizer` section with the contents of `optimizers/adam.yaml`.

## Directory Structure

Organize your configs logically:

```
configs/
├── base.yaml
├── optimizers/
│   ├── adam.yaml
│   ├── sgd.yaml
│   └── adamw.yaml
├── models/
│   ├── small.yaml
│   ├── base.yaml
│   └── large.yaml
└── schedulers/
    ├── constant.yaml
    └── cosine.yaml
```

## Examples

### Swap Optimizer

```bash
# Use Adam optimizer
python train.py -f configs/base.yaml optimizer=@configs/optimizers/adam.yaml

# Use SGD optimizer
python train.py -f configs/base.yaml optimizer=@configs/optimizers/sgd.yaml
```

### Change Model Size

```bash
# Small model
python train.py -f configs/base.yaml model=@configs/models/small.yaml

# Large model
python train.py -f configs/base.yaml model=@configs/models/large.yaml
```

### Multiple File Overrides

```bash
python train.py -f configs/base.yaml \
  model=@configs/models/large.yaml \
  optimizer=@configs/optimizers/adamw.yaml \
  scheduler=@configs/schedulers/cosine.yaml
```

## File Contents

Each file should contain valid YAML:

```yaml
# configs/optimizers/adam.yaml
type: Adam
lr: 0.001
betas: [0.9, 0.999]
eps: 1.0e-8
weight_decay: 0.0

# configs/optimizers/sgd.yaml
type: SGD
lr: 0.01
momentum: 0.9
weight_decay: 0.0001
```

## Combining with Other Overrides

Mix file overrides with parameter overrides:

```bash
python train.py -f configs/base.yaml \
  optimizer=@configs/optimizers/adam.yaml \
  optimizer.lr=0.01  # Override the loaded file's lr
```

## Relative Paths

File references use paths relative to the current working directory:

```bash
# If running from project root
python train.py -f configs/base.yaml optimizer=@configs/optimizers/adam.yaml

# If running from configs/ directory
cd configs
python ../train.py -f base.yaml optimizer=@optimizers/adam.yaml
```

## Tips

- **Use descriptive names** - `adamw.yaml` is clearer than `opt1.yaml`
- **Organize hierarchically** - Group related configs in subdirectories
- **Document options** - Add comments to config files explaining the settings
- **Version your configs** - Keep important combinations under source control

## See Also

- [CLI Overrides](cli-overrides.md) - Learn about parameter overrides
- [Basic Concepts](../getting-started/basic-concepts.md) - Understand configuration basics
