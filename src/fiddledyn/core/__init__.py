"""Core types and context classes for FiddleDyn.

This module provides the fundamental building blocks used throughout
the FiddleDyn library:

- Backend: Enum for selecting NeMo Run or Fiddle backends
- ParserContext: State management for parsing operations
- SerializationContext: State management for serialization
- DeferredReference: Placeholder for lazy reference resolution

Type Aliases:
- ConfigLike: Union of all Config/Partial types
- NemoConfigLike: NeMo Run Config/Partial types
- FiddleConfigLike: Fiddle Config/Partial types
"""

from .context import BaseContext, ParserContext, SerializationContext
from .reference import DeferredReference
from .types import Backend, ConfigLike, FiddleConfigLike, NemoConfigLike

__all__ = [
  "Backend",
  "BaseContext",
  "ConfigLike",
  "DeferredReference",
  "FiddleConfigLike",
  "NemoConfigLike",
  "ParserContext",
  "SerializationContext",
]
