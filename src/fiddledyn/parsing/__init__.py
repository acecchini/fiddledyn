"""Parsing module for converting dictionaries/YAML to Config objects.

This module provides classes and functions for parsing dictionary structures
(typically loaded from YAML) into Config/Partial object trees. Key features:

- Support for `_target_` to specify the class/function
- Support for `_partial_: true` to create Partial instead of Config
- Support for `_call_: false` to return the raw class/function
- DAG parsing using `_id_` and `_ref_` for shared objects

Classes:
    BaseParser: Abstract base class for parsers
    ConfigParser: Main implementation for parsing dicts to configs

Functions:
    dict_to_config: Convert a dictionary to a Config object
"""

from .base import BaseParser
from .parser import ConfigParser, dict_to_config

__all__ = ["BaseParser", "ConfigParser", "dict_to_config"]
