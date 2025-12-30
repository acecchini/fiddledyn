import importlib
import typing as tp
from collections.abc import Callable


def resolve_target(target_str: str) -> Callable[..., tp.Any]:
  """Import class/function from string path (e.g., 'pkg.module.Class')."""
  parts = target_str.split(".")
  for i in range(len(parts), 0, -1):
    module_path = ".".join(parts[:i])
    try:
      obj = importlib.import_module(module_path)
      for part in parts[i:]:
        obj = getattr(obj, part)
      return tp.cast(Callable[..., tp.Any], obj)
    except (ImportError, AttributeError):
      continue
  raise ImportError(f"Could not resolve target: {target_str}")


def get_target_name(fn_or_cls) -> str:
  """Convert a class/function back to its string path."""
  if hasattr(fn_or_cls, "__module__") and hasattr(fn_or_cls, "__qualname__"):
    return f"{fn_or_cls.__module__}.{fn_or_cls.__qualname__}"
  return str(fn_or_cls)
