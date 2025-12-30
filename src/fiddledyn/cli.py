# src/fiddledyn/cli.py
import sys

import fiddle as fdl
import nemo_run as run
import yaml

from .core import Backend, ParserContext
from .io import load_yaml
from .parser import dict_to_config
from .resolver import resolve_placeholders


def _set_nested_value(root, path_str, value):
  parts = path_str.split(".")
  current = root

  for i, part in enumerate(parts[:-1]):
    # --- CASE A: List ---
    if isinstance(current, list):
      try:
        idx = int(part)
        # Auto-expand list with None if index is out of bounds
        while len(current) <= idx:
          current.append(None)

        # Check if we are drilling into a 'None' hole
        if current[idx] is None:
          # We need to initialize the hole based on the *next* part
          next_part = parts[i + 1]
          try:
            int(next_part)
            current[idx] = []  # Next part is int -> List
          except ValueError:
            current[idx] = {}  # Next part is str -> Dict

        # Move pointer down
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
        # Attempt to retrieve existing value
        current = getattr(current, part)
      except (AttributeError, ValueError):
        # ValueError catches Fiddle's default_factory complaint
        # We auto-initialize the missing branch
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


def parse_cli(backend: str = "nemo"):
  args = sys.argv[1:]
  root_config = {}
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

      # FIX: Clear memo before new parse to prevent ID collisions
      ctx.memo.clear()
      root_config = load_yaml(filename, ctx)
      skip_next = True
    elif arg.startswith("--factory="):
      filename = arg.split("=", 1)[1].lstrip("@")

      # FIX: Clear memo
      ctx.memo.clear()
      root_config = load_yaml(filename, ctx)
    else:
      remaining_args.append(arg)

  # 2. Process Overrides
  for arg in remaining_args:
    if "=" not in arg:
      continue
    key, raw_val = arg.split("=", 1)

    # FIX: Clear memo before parsing this new argument value
    ctx.memo.clear()

    if raw_val.startswith("@"):
      val = load_yaml(raw_val[1:], ctx)
    else:
      raw_obj = yaml.safe_load(raw_val)
      val = dict_to_config(raw_obj, ctx)

    _set_nested_value(root_config, key, val)

  # 3. Resolve (Registry must persist, so we don't clear it)
  resolve_placeholders(root_config, ctx.registry)

  return root_config
