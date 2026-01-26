"""FiddleDyn: Dynamic, Structure-Aware Configuration for Fiddle and NeMo Run.

FiddleDyn is a robust configuration library that unifies CLI arguments, YAML files,
and Python objects into a single, flexible configuration graph. It extends standard
Fiddle/NeMo functionality with deep structural overrides, DAG (Directed Acyclic Graph)
support across files, lazy reference resolution, and seamless handling of raw class
references.

Key Features:
    - **Structure-Aware CLI**: Override nested config values using dot notation
    - **Global DAG Support**: Share object instances across files using `_id_`/`_ref_`
    - **Class References**: Pass raw classes using `_call_: False`
    - **Partial Configs**: Create partial function applications with `_partial_: True`
    - **File-Based Overrides**: Load YAML files as override values with `@file.yaml`
    - **Backend Agnostic**: Switch between `nemo_run` and `fiddle` backends

Installation:
    # Core (Fiddle only)
    pip install fiddledyn

    # With NeMo Run support
    pip install fiddledyn[nemo]

Quick Start:
    >>> import fiddledyn as dyn

    # Parse CLI arguments into a Config object
    >>> config = dyn.parse_cli()

    # Or load directly from YAML
    >>> config = dyn.load_yaml("config.yaml")

    # Convert back to dictionary
    >>> d = dyn.config_to_dict(config)

    # Save to YAML
    >>> dyn.dump_yaml(config, "output.yaml")

Public API:

    Core Types:
        Backend: Enum for selecting configuration backend (NEMO or FIDDLE)
        ParserContext: Manages parsing state including registry and memo
        DeferredReference: Placeholder for forward references in DAG structures

    Parsing:
        ConfigParser: Class for parsing dictionaries into Config objects
        dict_to_config: Function to convert a dictionary to Config
        parse_cli: Parse command-line arguments into Config

    Serialization:
        ConfigSerializer: Class for serializing Config objects to dictionaries
        config_to_dict: Function to convert Config to dictionary

    Resolution:
        ReferenceResolver: Class for resolving DeferredReference placeholders
        resolve_placeholders: Function to resolve all references in a tree

    I/O:
        load_yaml: Load and parse a YAML file into Config
        dump_yaml: Serialize Config to YAML string or file

    Utilities:
        resolve_target: Resolve a dotted string to a Python object
        get_target_name: Get the fully qualified name of a callable

Example YAML Configuration:
    ```yaml
    _target_: my_module.Trainer
    model:
      _target_: my_module.Model
      _id_: shared_model
      hidden_size: 512
    optimizer:
      _target_: torch.optim.Adam
      _partial_: true
      lr: 0.001
    evaluator:
      _target_: my_module.Evaluator
      model:
        _ref_: shared_model  # References the same model instance
    ```

Special YAML Keys:
    _target_: Dotted path to the class/function to instantiate
    _partial_: If True, creates a Partial instead of Config
    _call_: If False, returns the raw class/function reference
    _id_: Registers the object in the global registry
    _ref_: References a registered object by its ID
    _args_: List of positional arguments to pass

For more details, see the individual module docstrings:
    - fiddledyn.core: Core types and contexts
    - fiddledyn.parsing: Configuration parsing
    - fiddledyn.serialization: Configuration serialization
    - fiddledyn.resolution: Reference resolution
    - fiddledyn.cli: Command-line interface
    - fiddledyn.io: File I/O operations
"""

from .cli import parse_cli
from .core import Backend, DeferredReference, ParserContext
from .core.types import HAS_NEMO_RUN
from .io import dump_yaml, load_yaml
from .parsing import ConfigParser, dict_to_config
from .resolution import ReferenceResolver, resolve_placeholders
from .serialization import ConfigSerializer, config_to_dict
from .utils import get_target_name, resolve_target

__all__ = [
  # Core
  "Backend",
  "DeferredReference",
  "ParserContext",
  "HAS_NEMO_RUN",
  # Parsing
  "ConfigParser",
  "dict_to_config",
  # Serialization
  "ConfigSerializer",
  "config_to_dict",
  # Resolution
  "ReferenceResolver",
  "resolve_placeholders",
  # CLI
  "parse_cli",
  # I/O
  "dump_yaml",
  "load_yaml",
  # Utilities
  "get_target_name",
  "resolve_target",
]
