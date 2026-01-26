"""Reference resolver implementation.

This module provides the ReferenceResolver class for swapping
DeferredReference placeholders with their actual config objects.
"""

from typing import Any

import fiddle as fdl

from ..core import DeferredReference
from ..core.types import HAS_NEMO_RUN, run
from .base import BaseResolver


def _is_resolvable(val: Any) -> bool:
  """Check if value needs recursive resolution."""
  if isinstance(val, (dict, list, fdl.Config, fdl.Partial)):
    return True
  if HAS_NEMO_RUN and isinstance(val, (run.Config, run.Partial)):
    return True
  return False


def _is_config_like(obj: Any) -> bool:
  """Check if object is a Config or Partial from either backend."""
  if isinstance(obj, (fdl.Config, fdl.Partial)):
    return True
  if HAS_NEMO_RUN and isinstance(obj, (run.Config, run.Partial)):
    return True
  return False


class ReferenceResolver(BaseResolver):
  """Resolves DeferredReference placeholders in configuration trees.

  After parsing YAML with DAG references, some references may be
  "deferred" (the _ref_ appeared before the _id_ definition). This
  resolver traverses the tree and swaps DeferredReference objects
  with the actual config objects from the registry.

  Example:
      >>> resolver = ReferenceResolver()
      >>> resolver.resolve(config, ctx.registry)
      >>> # All DeferredReference objects are now resolved
  """

  def resolve(self, node: Any, registry: dict[str, Any]) -> None:
    """Resolve references in the configuration tree.

    Traverses the entire tree and replaces DeferredReference objects
    with their corresponding objects from the registry.

    Args:
        node: The root of the configuration tree to resolve.
        registry: Dictionary mapping reference IDs to their objects.

    Raises:
        ValueError: If a reference ID is not found in the registry.
    """
    self._resolve_recursive(node, registry, set())

  def _resolve_recursive(
    self, node: Any, registry: dict[str, Any], visited: set[int]
  ) -> None:
    """Recursively resolve DeferredReference objects.

    Handles all container types: dicts, lists, and Config/Partial objects.
    Tracks visited nodes to avoid infinite loops in cyclic structures.

    Args:
        node: The current node in the tree.
        registry: Dictionary mapping reference IDs to their objects.
        visited: Set of already-visited object IDs (cycle detection).

    Raises:
        ValueError: If a reference ID is not found in the registry.
    """
    node_id = id(node)
    if node_id in visited:
      return
    visited.add(node_id)

    def resolve_val(val: Any) -> Any:
      if isinstance(val, DeferredReference):
        if val.name not in registry:
          raise ValueError(
            f"Reference '{val.name}' not found. Available IDs: {list(registry.keys())}"
          )
        return registry[val.name]

      if _is_resolvable(val):
        self._resolve_recursive(val, registry, visited)
      return val

    if isinstance(node, dict):
      for k, v in node.items():
        node[k] = resolve_val(v)
    elif isinstance(node, list):
      for i, v in enumerate(node):
        node[i] = resolve_val(v)
    elif _is_config_like(node):
      for k, v in node.__arguments__.items():
        node.__arguments__[k] = resolve_val(v)


def resolve_placeholders(node: Any, registry: dict[str, Any]) -> None:
  """Resolve all DeferredReference objects in a configuration tree.

  Convenience function that creates a ReferenceResolver and resolves
  all deferred references in the given tree.

  This function should be called after loading all YAML files that may
  contain cross-references, but before using the configuration.

  Args:
      node: The root of the configuration tree to resolve.
      registry: Dictionary mapping reference IDs to their objects.
          Typically obtained from `ParserContext.registry`.

  Raises:
      ValueError: If a reference ID is not found in the registry.

  Example:
      >>> ctx = ParserContext(backend=Backend.NEMO)
      >>> config = load_yaml("config.yaml", ctx)
      >>> resolve_placeholders(config, ctx.registry)
      >>> # config is now fully resolved, safe to use
  """
  resolver = ReferenceResolver()
  resolver.resolve(node, registry)
