"""Context classes for managing parsing and serialization state.

This module provides context classes that maintain state during parsing
and serialization operations, enabling features like DAG reference tracking.
"""

from abc import ABC, abstractmethod
from typing import Any

from .types import Backend


class BaseContext(ABC):
  """Abstract base class for context objects.

  Context objects maintain state during multi-step operations like
  parsing or serialization. They can be reset to clear accumulated state.
  """

  @abstractmethod
  def reset(self) -> None:
    """Reset the context state.

    Clears accumulated state to prepare for a new operation.
    Subclasses define what exactly gets cleared.
    """
    ...


class ParserContext(BaseContext):
  """Context for managing parser state during YAML/dict parsing.

  Tracks two types of state:
  - memo: Local references within a single YAML file
  - registry: Global references across multiple files

  The memo is cleared when loading a new file, while the registry
  persists to enable cross-file references.

  Attributes:
      memo: Dictionary mapping _id_ values to objects within current file.
      registry: Dictionary mapping _id_ values to objects across all files.
      backend: The configuration backend (NEMO or FIDDLE).

  Example:
      >>> ctx = ParserContext(backend=Backend.FIDDLE)
      >>> config1 = load_yaml("base.yaml", ctx)
      >>> config2 = load_yaml("override.yaml", ctx)  # Can reference config1's _id_s
      >>> resolve_placeholders(config2, ctx.registry)
  """

  def __init__(self, backend: Backend = Backend.FIDDLE) -> None:
    """Initialize a parser context.

    Args:
        backend: The configuration backend to use. Defaults to FIDDLE.
    """
    self.memo: dict[str, Any] = {}
    self.registry: dict[str, Any] = {}
    self.backend = backend

  def reset(self) -> None:
    """Reset the memo (local references).

    Clears the memo while preserving the registry. This is called
    between loading different files to prevent incorrect local
    references while maintaining cross-file reference capability.
    """
    self.memo.clear()
    # Note: registry is intentionally NOT cleared (cross-file refs)


class SerializationContext(BaseContext):
  """Context for managing serialization state.

  Tracks which objects have been serialized and assigns unique IDs
  for objects that appear multiple times (DAG structure).

    Attributes:
      ref_counts: Pre-computed reference counts for each object.
      include_defaults: Whether to include default parameter values.
      deep_defaults: Whether to recursively expand callable defaults.
      json_serializable: Whether to coerce leaf values into JSON-safe
        scalar/list forms.
      memo: Maps object id() to assigned _id_ string.

  Example:
      >>> ref_counts = _tally_references(config, {}, set())
      >>> ctx = SerializationContext(ref_counts)
      >>> serialized = _serialize_recursive(config, ctx)
  """

  def __init__(
    self,
    ref_counts: dict[int, int],
    include_defaults: bool = False,
    deep_defaults: bool = True,
    json_serializable: bool = False,
  ) -> None:
    """Initialize a serialization context.

    Args:
        ref_counts: Pre-computed dictionary mapping object id() to
            reference count. Objects with count > 1 are shared and
            need _id_/_ref_ handling.
        include_defaults: Whether to include default parameter values
            in the serialized output.
        deep_defaults: Whether to recursively expand callable defaults
            to include their own parameter defaults. Only applies when
            include_defaults is True. If False, callable defaults are
            serialized with just `_target_` and `_call_: false` without
            their own defaults.
        json_serializable: Whether to coerce leaf values into JSON-safe
          scalar/list forms.
    """
    self.ref_counts = ref_counts
    self.include_defaults = include_defaults
    self.deep_defaults = deep_defaults
    self.json_serializable = json_serializable
    self.memo: dict[int, str] = {}
    self._counter = 0

  def reset(self) -> None:
    """Reset the serialization state.

    Clears the memo and counter to prepare for a new serialization.
    """
    self.memo.clear()
    self._counter = 0

  def get_ref(self, obj_id: int) -> str | None:
    """Get the assigned reference ID for an object.

    Args:
        obj_id: The id() of the object to look up.

    Returns:
        The assigned _id_ string if the object was already serialized,
        None otherwise.
    """
    return self.memo.get(obj_id)

  def assign_id(self, obj_id: int) -> str:
    """Assign a unique reference ID to an object.

    Called when first encountering a shared object during serialization.
    Generates a unique ID like "obj_1", "obj_2", etc.

    Args:
        obj_id: The id() of the object to assign an ID to.

    Returns:
        The newly assigned _id_ string.
    """
    self._counter += 1
    new_id = f"obj_{self._counter}"
    self.memo[obj_id] = new_id
    return new_id

  def is_shared(self, obj_id: int) -> bool:
    """Check if an object is referenced multiple times.

    Args:
        obj_id: The id() of the object to check.

    Returns:
        True if the object has more than one reference, False otherwise.
    """
    return self.ref_counts.get(obj_id, 0) > 1
