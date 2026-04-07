"""File I/O operations for FiddleDyn configurations.

This module provides functions for loading configurations from YAML files
and dumping configurations back to YAML format.

Functions:
    load_yaml: Load a YAML file into a Config object or raw dictionary.
    dump_yaml: Serialize a Config object to YAML string or file.
"""

import pathlib
from typing import Any

import yaml

from .core import ParserContext
from .parsing import dict_to_config
from .serialization import config_to_dict


def load_yaml(
  file_path: str, ctx: ParserContext | None = None, as_dict: bool = False
) -> Any:
  """Load a YAML file into a configuration object.

  Parses a YAML file and converts it into a Config/Partial object tree
  (or returns the raw dictionary if `as_dict=True`).

  Args:
      file_path: Path to the YAML file to load.
      ctx: Parser context for maintaining state across multiple loads.
          The context tracks DAG references (_id_/_ref_) and backend settings.
          If None, a fresh context with NEMO backend is created.
      as_dict: If True, return the raw dictionary from YAML parsing without
          converting to Config objects. Useful for inspection or when you need
          the raw structure.

  Returns:
      If `as_dict=False` (default): A Config or Partial object tree representing
      the YAML structure, with nested configs properly instantiated.
      If `as_dict=True`: A raw Python dictionary as parsed by PyYAML.

  Raises:
      FileNotFoundError: If the specified file doesn't exist.
      yaml.YAMLError: If the YAML is malformed.

  Example:
      >>> config = load_yaml("model.yaml")
      >>> config.hidden_size
      512

      >>> # With explicit context
      >>> ctx = ParserContext(backend=Backend.NEMO)
      >>> config = load_yaml("model.yaml", ctx)

      >>> # Get raw dict instead
      >>> data = load_yaml("model.yaml", as_dict=True)
      >>> data["hidden_size"]
      512
  """
  if ctx is None:
    ctx = ParserContext()
  with pathlib.Path(file_path).open("r", encoding="utf-8") as f:
    data = yaml.safe_load(f)
    if as_dict:
      return data
    return dict_to_config(data, ctx=ctx)


def dump_yaml(
  obj: Any, file_path: str | None = None, include_defaults: bool = False
) -> str | None:
  """Serialize a configuration object to YAML format.

  Converts a Config/Partial object tree back to YAML representation.
  Handles nested configs, DAG references (using _id_/_ref_), and properly
  marks Partial objects with `_partial_: true`.

  Args:
      obj: The configuration object to serialize. Can be a Config, Partial,
          or any nested structure containing these.
      file_path: Optional path to write the YAML output. If None, returns
          the YAML as a string.
      include_defaults: If True, include parameters with default values in
          the output. If False (default), only explicitly set values are
          included, resulting in more concise YAML.

  Returns:
      If `file_path` is None: The YAML representation as a string.
      If `file_path` is provided: None (output is written to file).

  Example:
      >>> config = run.Config(Model, hidden_size=512)
      >>> yaml_str = dump_yaml(config)
      >>> print(yaml_str)
      _target_: mymodule.Model
      hidden_size: 512

      >>> # Write directly to file
      >>> dump_yaml(config, "output.yaml")

      >>> # Include default values
      >>> dump_yaml(config, include_defaults=True)
  """
  data = config_to_dict(obj, include_defaults=include_defaults)
  yaml_str = yaml.dump(data, sort_keys=False, default_flow_style=None)
  if file_path:
    pathlib.Path(file_path).write_text(yaml_str, encoding="utf-8")
    return None
  return yaml_str
