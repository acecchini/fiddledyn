"""Utility functions for FiddleDyn.

This module provides helper functions for resolving Python target paths
and converting objects back to their string representations.

Functions:
    resolve_target: Convert a dot-path string to a Python class/function.
    get_target_name: Convert a class/function back to its dot-path string.
"""

import importlib
import pydoc
from typing import Any


def resolve_target(target: str) -> Any:
  """Resolve a dot-path string to a Python object (class, function, etc.).

  Given a fully qualified name like "mypackage.mymodule.MyClass", returns
  the actual Python object. Uses pydoc.locate first, then falls back to
  importlib for deeper paths.

  Args:
      target: A dot-separated path to a Python object.
          Examples: "torch.nn.Linear", "mymodule.MyClass", "builtins.int"

  Returns:
      The resolved Python object (class, function, module, etc.).

  Raises:
      ImportError: If the target cannot be resolved (module not found,
          attribute doesn't exist, etc.).

  Examples:
      >>> resolve_target("builtins.int")
      <class 'int'>

      >>> resolve_target("collections.OrderedDict")
      <class 'collections.OrderedDict'>

      >>> resolve_target("json.dumps")
      <function dumps at ...>
  """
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


def get_target_name(fn_or_cls: Any) -> str:
  """Convert a class or function to its fully qualified dot-path string.

  Given a Python object (class, function), returns its fully qualified name
  that can be used with `resolve_target` to get back the same object.

  Args:
      fn_or_cls: A Python class, function, or other object with `__module__`
          and `__qualname__` attributes.

  Returns:
      The fully qualified name as a string (e.g., "mymodule.MyClass").
      Falls back to str(fn_or_cls) if the object lacks the required attributes.

  Examples:
      >>> from collections import OrderedDict
      >>> get_target_name(OrderedDict)
      'collections.OrderedDict'

      >>> get_target_name(int)
      'builtins.int'

      >>> def my_func():
      ...   pass
      >>> get_target_name(my_func)
      '__main__.my_func'
  """
  if hasattr(fn_or_cls, "__module__") and hasattr(fn_or_cls, "__qualname__"):
    return f"{fn_or_cls.__module__}.{fn_or_cls.__qualname__}"
  return str(fn_or_cls)
