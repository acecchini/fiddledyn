# IO API

File loading and configuration I/O functions.

## Overview

The IO module provides convenient functions for loading and saving configurations:

- **load_yaml()** - Load YAML configuration files
- **parse_cli()** - Parse command-line arguments for configuration
- **serialize()** - Serialize configurations to different formats

## Main Functions

### load_yaml()

Load a YAML configuration file:

```python
import fiddledyn as dyn

config = dyn.load_yaml("config.yaml")
```

With a parser context:

```python
ctx = dyn.ParserContext()
config = dyn.load_yaml("config.yaml", ctx=ctx)
```

### parse_cli()

Parse configuration from command-line arguments:

```python
config = dyn.parse_cli()
```

This automatically handles:
- `-f` flag for config file path
- Override arguments like `key=value`
- File references with `@file.yaml`

### resolve_placeholders()

Resolve placeholder references in configuration:

```python
dyn.resolve_placeholders(config, ctx.registry)
```

## See Also

- [Quick Start](../getting-started/quick-start.md)
- [CLI Overrides](../features/cli-overrides.md)


