"""Abstract base class for configuration serializers.

This module defines the interface that all serializers must implement.
"""

from abc import ABC, abstractmethod
from typing import Any


class BaseSerializer(ABC):
  """Abstract base class for configuration serializers.

  Defines the interface for serializing Config/Partial objects to
  dictionaries and YAML format. Subclasses must implement both
  `serialize` and `to_yaml` methods.

  Example:
      >>> class MySerializer(BaseSerializer):
      ...   def serialize(self, obj):
      ...     # Custom serialization logic
      ...     pass
      ...
      ...   def to_yaml(self, obj, file_path=None):
      ...     # Custom YAML output logic
      ...     pass
  """

  @abstractmethod
  def serialize(self, obj: Any) -> Any:
    """Serialize a configuration object to a dictionary.

    Args:
        obj: The configuration object to serialize.

    Returns:
        A dictionary representation of the configuration.
    """
    ...

  @abstractmethod
  def to_yaml(self, obj: Any, file_path: str | None = None) -> str | None:
    """Serialize a configuration object to YAML format.

    Args:
        obj: The configuration object to serialize.
        file_path: Optional path to write the YAML output.

    Returns:
        The YAML string if file_path is None, otherwise None.
    """
    ...
