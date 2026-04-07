"""Configuration serializer implementation.

This module provides the ConfigSerializer class for converting Config/Partial
objects to dictionary form, with proper handling of:

- Partial types (adds `_partial_: true`)
- DAG structures (uses `_id_` and `_ref_` for shared objects)
- Raw class/function references (adds `_call_: false`)
- Nested configs and lists
- Optional default value inclusion with recursive callable expansion
"""

import collections
import inspect
import pathlib
from typing import Any

import fiddle as fdl
import yaml

from ..core import SerializationContext
from ..core.types import HAS_NEMO_RUN, run
from ..utils import get_target_name
from .base import BaseSerializer


def _is_config_like(obj: Any) -> bool:
  """Check if object is a Config or Partial from either backend."""
  if isinstance(obj, (fdl.Config, fdl.Partial)):
    return True
  if HAS_NEMO_RUN and isinstance(obj, (run.Config, run.Partial)):
    return True
  return False


def _is_partial_like(obj: Any) -> bool:
  """Check if object is a Partial from either backend."""
  if isinstance(obj, fdl.Partial):
    return True
  if HAS_NEMO_RUN and isinstance(obj, run.Partial):
    return True
  return False


def _is_serializable_callable(obj: Any) -> bool:
  """Check if an object is a serializable callable.

  Returns True for any callable that can be serialized with `_target_`
  and `_call_: false`. This includes classes, functions, built-in
  functions, methods, and any object with a `__call__` method.

  Args:
      obj: The object to check.

  Returns:
      True if the object is callable and can be serialized, False otherwise.
      Returns False for Config/Partial objects (handled separately).
  """
  # Exclude Config/Partial objects - they are handled separately
  if _is_config_like(obj):
    return False
  # Accept any callable
  return callable(obj)


def _get_target_path(fn_or_cls: Any) -> str:
  """Get the target path string for a callable.

  Delegates to :func:`~fiddledyn.utils.get_target_name` which handles
  C-extension callables whose ``__qualname__`` differs from the public
  attribute name.

  Args:
      fn_or_cls: A class or function.

  Returns:
      The fully qualified dotted path string.
  """
  return get_target_name(fn_or_cls)


class ConfigSerializer(BaseSerializer):
  """Serializes Config/Partial objects to dictionaries.

  Handles the full serialization process including:
  - Converting nested Config/Partial objects recursively
  - Detecting shared objects (DAG) and using _id_/_ref_
  - Properly marking Partial types with `_partial_: true`
  - Serializing raw class/function references with `_call_: false`
  - Optionally including default parameter values
  - Control over recursive expansion of callable defaults

  Attributes:
      include_defaults: Whether to include default parameter values.
      deep_defaults: Whether to recursively expand callable defaults.

  Example:
      >>> serializer = ConfigSerializer()
      >>> config = run.Config(Model, hidden_size=512)
      >>> dict_repr = serializer.serialize(config)
      >>> print(dict_repr)
      {'_target_': 'mymodule.Model', 'hidden_size': 512}

      >>> # Include defaults with deep expansion (default)
      >>> serializer = ConfigSerializer(include_defaults=True)
      >>> dict_repr = serializer.serialize(config)

      >>> # Include defaults without expanding callable defaults
      >>> serializer = ConfigSerializer(include_defaults=True, deep_defaults=False)
      >>> dict_repr = serializer.serialize(config)
  """

  def __init__(
    self, include_defaults: bool = False, deep_defaults: bool = True
  ) -> None:
    """Initialize the serializer.

    Args:
        include_defaults: If True, include parameters that have default
            values in the serialized output. If False (default), only
            explicitly set parameters are included.
        deep_defaults: If True (default) and include_defaults is True,
            callable defaults (classes and functions) are recursively
            expanded to include their own parameter defaults. If False,
            callable defaults are serialized with just `_target_` and
            `_call_: false` without their own defaults.
    """
    self.include_defaults = include_defaults
    self.deep_defaults = deep_defaults

  def serialize(self, obj: Any) -> Any:
    """Serialize a configuration object to a dictionary.

    First tallies references to detect shared objects (DAG), then
    recursively serializes the entire structure.

    Args:
        obj: The configuration object to serialize. Can be a Config,
            Partial, list, dict, or primitive value.

    Returns:
        A dictionary representation suitable for YAML output, with
        `_target_`, `_partial_`, `_id_`, and `_ref_` keys as needed.
    """
    ref_counts: dict[int, int] = collections.defaultdict(int)
    self._tally_references(obj, ref_counts, set())

    ctx = SerializationContext(ref_counts, self.include_defaults, self.deep_defaults)
    return self._serialize_recursive(obj, ctx)

  def to_yaml(self, obj: Any, file_path: str | None = None) -> str | None:
    """Serialize a configuration object to YAML format.

    Args:
        obj: The configuration object to serialize.
        file_path: Optional path to write the YAML output. If None,
            returns the YAML as a string.

    Returns:
        The YAML string if file_path is None, otherwise None.
    """
    data = self.serialize(obj)
    yaml_str = yaml.dump(data, sort_keys=False, default_flow_style=None)
    if file_path:
      pathlib.Path(file_path).write_text(yaml_str, encoding="utf-8")
      return None
    return yaml_str

  def _tally_references(
    self, cfg: Any, counts: dict[int, int], visited_ids: set[int], depth: int = 0
  ) -> None:
    """Count references to detect shared objects (DAG).

    Traverses the configuration tree and counts how many times each
    Config/Partial object is referenced. Objects with count > 1 need
    _id_/_ref_ handling during serialization.

    Also handles raw callables (classes/functions) when include_defaults
    is True, to properly tally their nested defaults.

    Args:
        cfg: The current node in the configuration tree.
        counts: Dictionary mapping object id() to reference count.
        visited_ids: Set of object id()s already fully visited.
        depth: Current recursion depth (for preventing infinite loops).
    """
    # Prevent infinite recursion
    if depth > 100:
      return

    if isinstance(cfg, (list, tuple)):
      for item in cfg:
        self._tally_references(item, counts, visited_ids, depth + 1)
      return
    if isinstance(cfg, dict):
      for value in cfg.values():
        self._tally_references(value, counts, visited_ids, depth + 1)
      return

    # Handle raw callables (for _call_: false support)
    if _is_serializable_callable(cfg):
      # If include_defaults AND deep_defaults, tally references in the callable's defaults
      if self.include_defaults and self.deep_defaults:
        try:
          sig = inspect.signature(cfg)
          for param in sig.parameters.values():
            if param.kind in (
              inspect.Parameter.VAR_POSITIONAL,
              inspect.Parameter.VAR_KEYWORD,
            ):
              continue
            if param.default is not inspect.Parameter.empty:
              self._tally_references(param.default, counts, visited_ids, depth + 1)
        except (ValueError, TypeError):
          pass
      return

    if not _is_config_like(cfg):
      return

    obj_id = id(cfg)
    counts[obj_id] += 1
    if obj_id in visited_ids:
      return
    visited_ids.add(obj_id)

    for arg_val in cfg.__arguments__.values():
      self._tally_references(arg_val, counts, visited_ids, depth + 1)

    if self.include_defaults:
      try:
        sig = inspect.signature(cfg.__fn_or_cls__)
        pos_index = 0
        all_args = cfg.__arguments__
        for name, param in sig.parameters.items():
          is_present = False
          if param.kind == inspect.Parameter.POSITIONAL_ONLY:
            if pos_index in all_args:
              is_present = True
            pos_index += 1
          elif name in all_args:
            is_present = True

          if not is_present and param.default is not inspect.Parameter.empty:
            self._tally_references(param.default, counts, visited_ids, depth + 1)
      except (ValueError, TypeError):
        pass

  def _serialize_recursive(
    self, cfg: Any, ctx: SerializationContext, depth: int = 0
  ) -> Any:
    """Recursively serialize a configuration object.

    Handles all types: primitives, lists, dicts, Config/Partial objects,
    and raw callables (classes/functions for _call_: false).
    For shared objects (ref count > 1), assigns _id_ on first occurrence
    and uses _ref_ on subsequent occurrences.

    Args:
        cfg: The current node to serialize.
        ctx: Serialization context tracking state.
        depth: Current recursion depth (for preventing infinite loops).

    Returns:
        The serialized representation of the node.
    """
    # Prevent infinite recursion
    if depth > 100:
      return cfg

    if isinstance(cfg, (list, tuple)):
      return [self._serialize_recursive(x, ctx, depth + 1) for x in cfg]
    if isinstance(cfg, dict):
      return {k: self._serialize_recursive(v, ctx, depth + 1) for k, v in cfg.items()}

    # Handle raw class/function references (for _call_: false round-trip)
    if _is_serializable_callable(cfg):
      output: dict[str, Any] = {"_target_": _get_target_path(cfg), "_call_": False}
      # If include_defaults AND deep_defaults, also include the callable's parameter defaults
      if ctx.include_defaults and ctx.deep_defaults:
        try:
          sig = inspect.signature(cfg)
          for name, param in sig.parameters.items():
            if param.kind in (
              inspect.Parameter.VAR_POSITIONAL,
              inspect.Parameter.VAR_KEYWORD,
            ):
              continue
            if param.default is not inspect.Parameter.empty:
              output[name] = self._serialize_recursive(param.default, ctx, depth + 1)
        except (ValueError, TypeError):
          pass
      return output

    if not _is_config_like(cfg):
      return cfg

    obj_id = id(cfg)
    count = ctx.ref_counts[obj_id]
    current_id: str | None = None

    if count > 1:
      existing_id = ctx.get_ref(obj_id)
      if existing_id:
        return {"_ref_": existing_id}
      current_id = ctx.assign_id(obj_id)

    fn_or_cls = cfg.__fn_or_cls__
    target_path = _get_target_path(fn_or_cls)

    output = {"_target_": target_path}

    # Add _partial_ flag for Partial types
    if _is_partial_like(cfg):
      output["_partial_"] = True

    if current_id is not None:
      output["_id_"] = current_id

    all_args = cfg.__arguments__
    try:
      sig = inspect.signature(fn_or_cls)
      pos_args: list[Any] = []
      kw_args: dict[str, Any] = {}
      pos_index = 0
      consumed_keys: set[str | int] = set()

      for name, param in sig.parameters.items():
        val = None
        has_value = False

        if param.kind == inspect.Parameter.POSITIONAL_ONLY:
          if pos_index in all_args:
            val = all_args[pos_index]
            has_value = True
            consumed_keys.add(pos_index)
        elif (
          param.kind == inspect.Parameter.VAR_KEYWORD
          or param.kind == inspect.Parameter.VAR_POSITIONAL
        ):
          continue
        elif name in all_args:
          val = all_args[name]
          has_value = True
          consumed_keys.add(name)

        if not has_value and ctx.include_defaults:
          if param.default is not inspect.Parameter.empty:
            val = param.default
            has_value = True

        if has_value:
          serialized_val = self._serialize_recursive(val, ctx, depth + 1)
          if param.kind == inspect.Parameter.POSITIONAL_ONLY:
            if pos_index == len(pos_args):
              pos_args.append(serialized_val)
          else:
            kw_args[name] = serialized_val

        if param.kind == inspect.Parameter.POSITIONAL_ONLY:
          pos_index += 1

      for key, val in all_args.items():
        if key not in consumed_keys:
          if isinstance(key, str):
            kw_args[key] = self._serialize_recursive(val, ctx, depth + 1)

      if pos_args:
        output["_args_"] = pos_args
      output.update(kw_args)

    except (ValueError, TypeError):
      output.update({
        str(k): self._serialize_recursive(v, ctx, depth + 1)
        for k, v in all_args.items()
      })

    return output


def config_to_dict(
  cfg: Any, include_defaults: bool = False, deep_defaults: bool = True
) -> Any:
  """Convert a Config object to a dictionary.

  Convenience function that creates a ConfigSerializer and serializes
  the given configuration. Callable values (classes, functions, methods)
  are serialized with `_target_` and `_call_: false`.

  Args:
      cfg: The configuration object to serialize.
      include_defaults: If True, include default parameter values.
      deep_defaults: If True (default) and include_defaults is True,
          callable defaults are recursively expanded to include their
          own parameter defaults. If False, callable defaults are
          serialized with just `_target_` and `_call_: false`.

  Returns:
      A dictionary representation of the configuration.

  Example:
      >>> config = run.Config(Model, hidden_size=512)
      >>> data = config_to_dict(config)
      >>> data["hidden_size"]
      512

      >>> # Include defaults with deep expansion
      >>> data = config_to_dict(config, include_defaults=True)

      >>> # Include defaults without expanding callable defaults
      >>> data = config_to_dict(config, include_defaults=True, deep_defaults=False)
  """
  serializer = ConfigSerializer(
    include_defaults=include_defaults, deep_defaults=deep_defaults
  )
  return serializer.serialize(cfg)


def dump_yaml(
  cfg: Any,
  file_path: str | None = None,
  include_defaults: bool = False,
  deep_defaults: bool = True,
) -> str | None:
  """Serialize a Config object to YAML format.

  Convenience function that creates a ConfigSerializer and converts
  the configuration to YAML. Callable values (classes, functions, methods)
  are serialized with `_target_` and `_call_: false`.

  Args:
      cfg: The configuration object to serialize.
      file_path: Optional path to write the YAML output.
      include_defaults: If True, include default parameter values.
      deep_defaults: If True (default) and include_defaults is True,
          callable defaults are recursively expanded to include their
          own parameter defaults. If False, callable defaults are
          serialized with just `_target_` and `_call_: false`.

  Returns:
      The YAML string if file_path is None, otherwise None.

  Example:
      >>> config = run.Config(Model, hidden_size=512)
      >>> yaml_str = dump_yaml(config)
      >>> print(yaml_str)
      _target_: mymodule.Model
      hidden_size: 512

      >>> # Include defaults without expanding callable defaults
      >>> yaml_str = dump_yaml(config, include_defaults=True, deep_defaults=False)
  """
  serializer = ConfigSerializer(
    include_defaults=include_defaults, deep_defaults=deep_defaults
  )
  return serializer.to_yaml(cfg, file_path)
