"""Serialization module for converting Config objects to dictionaries/YAML.

This module provides classes and functions for serializing Config/Partial
objects back to dictionary form suitable for YAML output. Key features:

- Proper handling of Partial types with `_partial_: true` flag
- DAG serialization using `_id_` and `_ref_` for shared objects
- Optional inclusion of default parameter values

Classes:
    BaseSerializer: Abstract base class for serializers
    ConfigSerializer: Main implementation for serializing configs

Functions:
    config_to_dict: Convert a Config object to a dictionary
    dump_yaml: Serialize a Config object to YAML format
"""

from .base import BaseSerializer
from .serializer import ConfigSerializer, config_to_dict, dump_yaml

__all__ = ["BaseSerializer", "ConfigSerializer", "config_to_dict", "dump_yaml"]
