"""Abstract base class for reference resolvers.

This module defines the interface that all resolvers must implement.
"""

from abc import ABC, abstractmethod
from typing import Any


class BaseResolver(ABC):
  """Abstract base class for reference resolvers.

  Defines the interface for resolving DeferredReference placeholders
  in a configuration tree. Subclasses must implement the `resolve` method.

  Example:
      >>> class MyResolver(BaseResolver):
      ...   def resolve(self, node, registry):
      ...     # Custom resolution logic
      ...     pass
  """

  @abstractmethod
  def resolve(self, node: Any, registry: dict[str, Any]) -> None:
    """Resolve references in the configuration tree.

    Args:
        node: The root of the configuration tree to resolve.
        registry: Dictionary mapping reference IDs to their objects.
    """
    ...
