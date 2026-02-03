# Core API

Core components of FiddleDyn for managing configuration state and references.

## Overview

The core module provides the fundamental building blocks for FiddleDyn:

- **ParserContext** - Manages state during parsing including registry and references
- **Reference** - Represents DAG references with IDs
- **Types** - Core type definitions

## ParserContext

The `ParserContext` class tracks state during configuration parsing:

```python
from fiddledyn.core import ParserContext

ctx = ParserContext()
ctx.registry["key"] = "value"  # Add to registry
```

### Methods

- `registry` - Dictionary for storing placeholder values
- `references` - Dictionary for tracking DAG references

## Key Classes

See the source code in `src/fiddledyn/core/` for detailed implementation.

## See Also

- [Getting Started](../getting-started/installation.md)
- [Basic Concepts](../getting-started/basic-concepts.md)


