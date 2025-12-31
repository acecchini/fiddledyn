# fiddledyn

**Dynamic, Structure-Aware Configuration for [Fiddle](https://github.com/google/fiddle) and [NeMo Run](https://github.com/NVIDIA/nemo_run).**

`fiddledyn` is a robust configuration parser that unifies CLI arguments, YAML files, and Python objects into a single, flexible graph. It extends standard Fiddle/NeMo functionality with deep structural overrides, DAG (Directed Acyclic Graph) support across files, lazy reference resolution, and seamless handling of raw class references.

## Features

* **Structure-Aware CLI**: Drill deeply into Dictionaries, Lists, and Config objects using dot notation (e.g., `model.layers.0.hidden_dim=1024`).
* **Global DAG Support**: Create shared object instances (diamonds/graphs) across different files and CLI arguments using `_id_` and `_ref_` with **lazy resolution** (order-agnostic).
* **Class & Function References**: Pass raw classes or functions (instead of instantiating them) using the `_call_: False` flag.
* **Unified Parsing**: Treat YAML files (`@file.yaml`), inline dictionaries (`"{...}"`), and primitives identically.
* **Positional Argument Support**: Full support for `*args` and Positional-Only parameters via the `_args_` key.
* **Smart Serialization**:
    * **Safeguarded `_args_`**: Prevents data corruption by detecting gaps in positional arguments.
    * **Verbose Mode**: Option to merge default values from function signatures into the output YAML.
* **Backend Agnostic**: Switch seamlessly between `nemo_run` (default) and `fiddle` objects.

## Quick Start

### 1. Define your Python Code
```python
# main.py
import fiddledyn as dyn
import fiddle as fdl

if __name__ == "__main__":
    # 1. Parse CLI (Defaults to nemo_run backend with bind_args=False)
    cfg = dyn.parse_cli()
    
    # 2. Build the object graph
    instance = fdl.build(cfg)
    print(instance)
    
    # 3. Save reproducibility report
    # include_defaults=True merges signature defaults into the YAML
    dyn.dump_yaml(cfg, "experiment_config.yaml", include_defaults=True)
```

### 2. Run with Powerful Overrides

**Basic Override:**
```bash
python main.py \
  -f conf/base.yaml \
  optimizer.lr=0.01 \
  model.layers.0.dropout=0.5
```

**Hot-Swap Objects (The `@` Syntax):**
Replace an entire branch with a new object loaded from a file.
```bash
python main.py \
  -f conf/bert.yaml \
  optimizer=@conf/adamw.yaml
```

**Inline Object Definition:**
Define complex objects directly in the CLI without a file.
```bash
python main.py \
  optimizer="{_target_: torch.optim.SGD, lr: 0.1, momentum: 0.9}"
```

---

## Advanced Features

### 1. The Global DAG (Shared Instances)
Standard YAML anchors (`&id` / `*id`) only work within a single file. `fiddledyn` introduces a global registry that works across **multiple files and CLI arguments**.

**Scenario:** Share a single `Backbone` instance between two different heads.

**`backbone.yaml`**
```yaml
_target_: my_lib.Backbone
_id_: shared_backbone  # <--- Register ID
dim: 512
```

**`heads.yaml`**
```yaml
head_a:
  _target_: my_lib.Classifier
  input: {_ref_: shared_backbone}  # <--- Reference ID
head_b:
  _target_: my_lib.Detector
  input: {_ref_: shared_backbone}  # <--- Reference ID
```

**CLI Execution (Order Agnostic):**
```bash
# Even if heads are loaded "before" the backbone definition, 
# fiddledyn's lazy resolution handles it correctly.
python main.py \
  heads=@heads.yaml \
  backbone=@backbone.yaml
```

### 2. Class References (`_call_: False`)
Sometimes you need to pass a class type (e.g., `torch.optim.Adam`) rather than an instance or configuration.

```yaml
_target_: my_lib.Trainer
# _call_: False tells the parser to return the class object, not build it.
optimizer_cls:
  _target_: torch.optim.Adam
  _call_: False
```

### 3. Positional Arguments (`_args_`)
For functions requiring positional arguments (or `*args`), use the `_args_` list.

```yaml
_target_: my_lib.create_layer
_args_: [10, 20]  # Passed as *args (10, 20)
bias: True        # Passed as **kwargs
```

### 4. Backend Switching
By default, `fiddledyn` uses `nemo_run` (specifically `nemo_run.Config(..., bind_args=False)`). To use pure `fiddle` objects:

```python
# In your python script
cfg = dyn.parse_cli(backend="fiddle")
```

## API Reference

### `parse_cli(backend="nemo")`
Parses `sys.argv`.
* `-f / --factory`: Sets the root config from a file.
* **Returns:** A `Config` object (or Dict) representing the un-built graph.

### `load_yaml(path, ctx)`
Loads a YAML file and converts it to a Config graph.
* **ctx:** A `ParserContext` containing the registry and backend settings.

### `dump_yaml(obj, path=None, include_defaults=False)`
Serializes a Config object back to YAML.
* **include_defaults:** If `True`, merges default values from function signatures into the output.
* **Safe Serialization:** Automatically guards against positional argument shifting.

## Directory Structure

```text
fiddledyn/
├── src/fiddledyn/
│   ├── core.py       # State, Backends, Reference Types
│   ├── io.py         # I/O and File Handling
│   ├── parser.py     # Recursive parsing logic (Pass 1)
│   ├── resolver.py   # DAG resolution logic (Pass 2)
│   ├── serializer.py # Config -> Dict conversion
│   ├── utils.py      # Helper functions
│   └── cli.py        # Entry point
```