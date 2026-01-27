"""Command-line interface for FiddleDyn configuration parsing.

This module provides the `parse_cli` function for loading configurations
from YAML files and applying command-line overrides. It supports:

- Loading base configs from YAML files using `-f`/`--factory`
- Overriding scalar values with `key=value` syntax
- Overriding with YAML files using `key=@file.yaml` syntax
- Deep nested overrides with dot notation: `model.encoder.vocab_size=50000`
- List index overrides: `callbacks.0.save_every=1000`

Example usage:
    python train.py -f config.yaml model.lr=0.001 optimizer=@adam.yaml
"""

import sys
from typing import Any

import fiddle as fdl
import yaml

from .core import Backend, ParserContext
from .core.types import HAS_NEMO_RUN, run
from .io import load_yaml
from .parsing import dict_to_config
from .resolution import resolve_placeholders


def _is_config_like(obj: Any) -> bool:
  """Check if object is a Config or Partial from either backend."""
  if isinstance(obj, (fdl.Config, fdl.Partial)):
    return True
  if HAS_NEMO_RUN and isinstance(obj, (run.Config, run.Partial)):
    return True
  return False


def _set_nested_value(root: Any, path_str: str, value: Any) -> None:
  """Set a value at a nested path within a configuration tree.

  Supports traversing through dictionaries, lists (by index), and Config objects.
  Creates intermediate containers as needed.

  Args:
      root: The root configuration object (dict, list, or Config).
      path_str: Dot-separated path to the target location (e.g., "model.encoder.vocab_size").
      value: The value to set at the target location.

  Raises:
      IndexError: If a list index in the path is invalid.
      TypeError: If attempting to traverse into an unsupported type.

  Example:
      >>> cfg = {"model": {"hidden_size": 512}}
      >>> _set_nested_value(cfg, "model.hidden_size", 1024)
      >>> cfg["model"]["hidden_size"]
      1024
  """
  parts = path_str.split(".")
  current = root

  for i, part in enumerate(parts[:-1]):
    # --- CASE A: List ---
    if isinstance(current, list):
      try:
        idx = int(part)
        while len(current) <= idx:
          current.append(None)

        if current[idx] is None:
          next_part = parts[i + 1]
          try:
            int(next_part)
            current[idx] = []
          except ValueError:
            current[idx] = {}

        current = current[idx]
      except (ValueError, IndexError) as e:
        raise IndexError(
          f"Invalid list index '{part}' at '{'.'.join(parts[: i + 1])}'"
        ) from e

    # --- CASE B: Dictionary ---
    elif isinstance(current, dict):
      if part not in current:
        next_part = parts[i + 1]
        try:
          int(next_part)
          current[part] = []
        except ValueError:
          current[part] = {}
      current = current[part]

    # --- CASE C: Config Object ---
    elif _is_config_like(current):
      try:
        current = getattr(current, part)
      except (AttributeError, ValueError):
        next_part = parts[i + 1]
        try:
          int(next_part)
          new_branch: list[Any] | dict[str, Any] = []
        except ValueError:
          new_branch = {}

        setattr(current, part, new_branch)
        current = new_branch
    else:
      raise TypeError(f"Cannot drill into type {type(current)} at '{part}'")

  # --- Set Leaf Value ---
  last = parts[-1]
  if isinstance(current, list):
    idx = int(last)
    while len(current) <= idx:
      current.append(None)
    current[idx] = value
  elif isinstance(current, dict):
    current[last] = value
  else:
    setattr(current, last, value)


def parse_cli(backend: str = "fiddle", as_dict: bool = False) -> dict[str, Any] | Any:
  """Parse command-line arguments into a configuration object.

  Loads a base configuration from a YAML file (specified with `-f` or `--factory`)
  and applies any overrides specified as additional arguments.

  Args:
      backend: The configuration backend to use. Either "fiddle" (default) for
          Fiddle configs or "nemo" for NeMo Run configs.
      as_dict: If True, return raw Python dictionaries instead of Config objects.
          Useful for inspection or when you need the raw structure. When True,
          DAG references are NOT resolved.

  Returns:
      The parsed configuration. If `as_dict=False` (default), returns Config/Partial
      objects with resolved references. If `as_dict=True`, returns raw dictionaries.

  Raises:
      ValueError: If `-f` is provided without a filename.
      FileNotFoundError: If a specified YAML file doesn't exist.

  Command-line syntax:
      - `-f <file>` or `--factory=<file>`: Load base config from YAML file
      - `key=value`: Override a value (YAML-parsed, so `key=123` becomes int)
      - `key=@file.yaml`: Load value from YAML file (for complex overrides)
      - `a.b.c=value`: Override nested values using dot notation
      - `list.0.field=value`: Override list item by index

  Examples:
      Basic usage with factory file:
          python train.py -f config.yaml

      With scalar overrides:
          python train.py -f config.yaml max_epochs=100 model.lr=0.001

      With file-based override (@ operator):
          python train.py -f config.yaml optimizer=@adam.yaml

      With list index override:
          python train.py -f config.yaml callbacks.0.save_every=5000

      Multiple overrides:
          python train.py -f base.yaml model=@big_model.yaml max_epochs=50 debug=true
  """
  args = sys.argv[1:]
  root_config: dict[str, Any] | Any = {}
  use_backend = Backend(backend.lower())
  ctx = ParserContext(backend=use_backend)

  remaining_args = []
  skip_next = False

  # 1. Factory Load
  for i, arg in enumerate(args):
    if skip_next:
      skip_next = False
      continue
    if arg in ("-f", "--factory"):
      if i + 1 >= len(args):
        raise ValueError("-f requires filename")
      filename = args[i + 1].lstrip("@")

      ctx.memo.clear()
      root_config = load_yaml(filename, ctx, as_dict=as_dict)
      skip_next = True
    elif arg.startswith("--factory="):
      filename = arg.split("=", 1)[1].lstrip("@")

      ctx.memo.clear()
      root_config = load_yaml(filename, ctx, as_dict=as_dict)
    else:
      remaining_args.append(arg)

  # 2. Process Overrides
  for arg in remaining_args:
    if "=" not in arg:
      continue
    key, raw_val = arg.split("=", 1)

    ctx.memo.clear()

    if raw_val.startswith("@"):
      val = load_yaml(raw_val[1:], ctx, as_dict=as_dict)
    else:
      raw_obj = yaml.safe_load(raw_val)
      if as_dict:
        val = raw_obj
      else:
        # Pass ctx explicitly to dict_to_config
        val = dict_to_config(raw_obj, ctx=ctx)

    _set_nested_value(root_config, key, val)

  # 3. Resolve (only when not returning dict)
  if not as_dict:
    resolve_placeholders(root_config, ctx.registry)

  return root_config
