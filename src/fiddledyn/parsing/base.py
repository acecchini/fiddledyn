"""Abstract base class for configuration parsers.

This module defines the interface that all parsers must implement.
"""

from abc import ABC, abstractmethod
from typing import Any

from ..core import ParserContext


class BaseParser(ABC):
  """Abstract base class for configuration parsers.

  Defines the interface for parsing dictionaries into Config/Partial
  objects. Subclasses must implement the `parse` method.

  Example:
      >>> class MyParser(BaseParser):
      ...   def parse(self, data, ctx=None):
      ...     # Custom parsing logic
      ...     pass
  """

  @abstractmethod
  def parse(self, data: Any, ctx: ParserContext | None = None) -> Any:
    """Parse data into configuration objects.

    Args:
        data: The data to parse (typically a dictionary from YAML).
        ctx: Optional parser context for maintaining state.

    Returns:
        The parsed configuration object(s).
    """
    ...
