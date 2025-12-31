import sys
import typing as tp

import fiddle as fdl
import nemo_run as run
import yaml

from .core import Backend, ParserContext
from .io import load_yaml
from .parser import dict_to_config
from .resolver import resolve_placeholders


def _set_nested_value(root: tp.Any, path_str: str, value: tp.Any) -> None:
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
    elif isinstance(current, (run.Config, run.Partial, fdl.Config, fdl.Partial)):
      try:
        current = getattr(current, part)
      except (AttributeError, ValueError):
        next_part = parts[i + 1]
        try:
          int(next_part)
          new_branch = []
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


def parse_cli(backend: str = "nemo") -> dict[str, tp.Any] | tp.Any:
  args = sys.argv[1:]
  root_config: dict[str, tp.Any] | tp.Any = {}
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
      root_config = load_yaml(filename, ctx)
      skip_next = True
    elif arg.startswith("--factory="):
      filename = arg.split("=", 1)[1].lstrip("@")

      ctx.memo.clear()
      root_config = load_yaml(filename, ctx)
    else:
      remaining_args.append(arg)

  # 2. Process Overrides
  for arg in remaining_args:
    if "=" not in arg:
      continue
    key, raw_val = arg.split("=", 1)

    ctx.memo.clear()

    if raw_val.startswith("@"):
      val = load_yaml(raw_val[1:], ctx)
    else:
      raw_obj = yaml.safe_load(raw_val)
      # Pass ctx explicitly to dict_to_config
      val = dict_to_config(raw_obj, ctx=ctx)

    _set_nested_value(root_config, key, val)

  # 3. Resolve
  resolve_placeholders(root_config, ctx.registry)

  return root_config
