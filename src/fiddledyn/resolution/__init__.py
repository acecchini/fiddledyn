"""Resolution module for resolving DAG references.

This module provides classes and functions for resolving DeferredReference
placeholders after parsing is complete. Key features:

- Swaps DeferredReference objects with actual config objects
- Handles nested references in dicts, lists, and configs
- Reports clear errors for undefined references

Classes:
    BaseResolver: Abstract base class for resolvers
    ReferenceResolver: Main implementation for resolving references

Functions:
    resolve_placeholders: Resolve all DeferredReference objects in a tree
"""

from .base import BaseResolver
from .resolver import ReferenceResolver, resolve_placeholders

__all__ = ["BaseResolver", "ReferenceResolver", "resolve_placeholders"]
