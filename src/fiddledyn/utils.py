import importlib
import pydoc
import typing as tp


def resolve_target(target: str) -> tp.Any:
  """Resolves a dot-path string to a Python object."""
  # Try pydoc first (standard)
  obj = pydoc.locate(target)
  if obj is not None:
    return obj

  # Fallback: importlib for modules or deeper paths
  try:
    module_path, name = target.rsplit(".", 1)
    module = importlib.import_module(module_path)
    return getattr(module, name)
  except (ImportError, ValueError, AttributeError) as e:
    raise ImportError(f"Could not resolve target: {target}") from e


def get_target_name(fn_or_cls) -> str:
  """Convert a class/function back to its string path."""
  if hasattr(fn_or_cls, "__module__") and hasattr(fn_or_cls, "__qualname__"):
    return f"{fn_or_cls.__module__}.{fn_or_cls.__qualname__}"
  return str(fn_or_cls)
