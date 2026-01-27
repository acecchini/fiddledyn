"""Configuration parser implementation.

This module provides the ConfigParser class for converting dictionary
structures into Config/Partial objects, with support for:

- Target resolution via `_target_`
- Partial configs via `_partial_: true`
- Raw class/function references via `_call_: false`
- DAG structures via `_id_` and `_ref_`
"""

from typing import Any

import fiddle as fdl

from ..core import Backend, DeferredReference, ParserContext
from ..core.types import check_nemo_available, run
from ..utils import resolve_target
from .base import BaseParser


class ConfigParser(BaseParser):
  """Parses dictionaries into Config/Partial objects.

  Handles the full parsing process including:
  - Resolving `_target_` strings to Python classes/functions
  - Creating Config or Partial based on `_partial_` flag
  - Returning raw classes when `_call_: false`
  - Tracking DAG references via `_id_` and `_ref_`

  Attributes:
      backend: The configuration backend (NEMO or FIDDLE).

  Example:
      >>> parser = ConfigParser(backend=Backend.NEMO)
      >>> data = {"_target_": "mymodule.Model", "hidden_size": 512}
      >>> config = parser.parse(data)
      >>> config.hidden_size
      512
  """

  def __init__(self, backend: Backend = Backend.FIDDLE) -> None:
    """Initialize the parser.

    Args:
        backend: The configuration backend to use. Determines whether
            nemo_run.Config or fiddle.Config objects are created.
    """
    self.backend = backend

  def parse(self, data: Any, ctx: ParserContext | None = None) -> Any:
    """Parse data into configuration objects.

    Args:
        data: The data to parse. Can be a dictionary with `_target_`,
            a list, or a primitive value.
        ctx: Optional parser context. If not provided, a new context
            is created with the parser's backend setting.

    Returns:
        The parsed result: a Config/Partial object, a list of such
        objects, or the original primitive value.
    """
    if ctx is None:
      ctx = ParserContext(self.backend)
    return self._parse_recursive(data, ctx)

  def _parse_recursive(self, d: Any, ctx: ParserContext) -> Any:
    """Recursively parse a data structure.

    Handles all cases: lists, primitives, references, regular dicts,
    and config dicts (with `_target_`).

    Args:
        d: The current node to parse.
        ctx: Parser context for state tracking.

    Returns:
        The parsed representation of the node.
    """
    # 1. Handle Lists
    if isinstance(d, list):
      return [self._parse_recursive(x, ctx) for x in d]

    # 2. Handle non-dicts (primitives)
    if not isinstance(d, dict):
      return d

    # 3. Handle DAG References (_ref_)
    if "_ref_" in d:
      ref_id = d["_ref_"]

      # A. Try Local Memo
      if ref_id in ctx.memo:
        return ctx.memo[ref_id]

      # B. Try Global Registry
      if ref_id in ctx.registry:
        return ctx.registry[ref_id]

      # C. Defer Resolution
      return DeferredReference(ref_id)

    # 4. Recursive parsing of children (Copy dict to avoid mutating source)
    parsed_args: dict[str, Any] = {}
    for k, v in d.items():
      # Skip special keys
      if k in ("_target_", "_id_", "_call_", "_partial_", "_args_"):
        continue
      parsed_args[k] = self._parse_recursive(v, ctx)

    # 5. Handle Regular Dictionaries (No _target_)
    if "_target_" not in d:
      for k in ("_id_", "_call_", "_partial_", "_args_"):
        if k in d:
          parsed_args[k] = self._parse_recursive(d[k], ctx)
      return parsed_args

    # 6. Process Config Object
    target_str = d["_target_"]

    # A. Check _call_ flag (Default: True)
    should_call = d.get("_call_", True)

    # B. Resolve Target
    fn_or_cls = resolve_target(target_str)

    # C. If _call_ is False, return reference (ignore partial/args)
    if not should_call:
      obj = fn_or_cls
    else:
      # D. Handle Positional Arguments (_args_)
      pos_args: list[Any] = []
      if "_args_" in d:
        raw_args = d["_args_"]
        if isinstance(raw_args, list):
          pos_args = [self._parse_recursive(x, ctx) for x in raw_args]

      # E. Build Config/Partial
      is_partial = d.get("_partial_", False)

      # [FIX] Handle collision for meta-configs (Config of a Config)
      # The Config constructor's first arg is named 'fn_or_cls'.
      # If we pass 'fn_or_cls' as a kwarg, it collides with the positional target.
      explicit_fn_or_cls_arg = None
      if "fn_or_cls" in parsed_args:
        explicit_fn_or_cls_arg = parsed_args.pop("fn_or_cls")

      if ctx.backend == Backend.NEMO:
        check_nemo_available()
        cls = run.Partial if is_partial else run.Config
        obj = cls(fn_or_cls, *pos_args, **parsed_args, bind_args=False)

      elif ctx.backend == Backend.FIDDLE:
        cls = fdl.Partial if is_partial else fdl.Config
        obj = cls(fn_or_cls, *pos_args, **parsed_args)
      else:
        raise ValueError(f"Unknown backend: {ctx.backend}")

      # [FIX] Restore the colliding argument directly into the arguments storage
      if explicit_fn_or_cls_arg is not None:
        obj.__arguments__["fn_or_cls"] = explicit_fn_or_cls_arg

    # 7. Handle DAG Definitions (_id_)
    if "_id_" in d:
      obj_id = d["_id_"]
      ctx.memo[obj_id] = obj
      ctx.registry[obj_id] = obj

    return obj


def dict_to_config(
  d: dict[str, Any] | Any,
  backend: Backend = Backend.FIDDLE,
  ctx: ParserContext | None = None,
) -> Any:
  """Convert a dictionary to a Config object.

  Convenience function that creates a ConfigParser and parses
  the given dictionary structure.

  Args:
      d: The dictionary to convert. Can also be a list or primitive.
      backend: The configuration backend to use if creating a new
          context. Ignored if `ctx` is provided.
      ctx: Optional parser context. If provided, uses the context's
          backend setting and shares state (for cross-file references).

  Returns:
      The parsed configuration object(s).

  Examples:
      >>> data = {"_target_": "mymodule.Model", "hidden_size": 512}
      >>> config = dict_to_config(data)
      >>> config.hidden_size
      512

      >>> # With explicit backend
      >>> config = dict_to_config(data, backend=Backend.FIDDLE)

      >>> # With shared context
      >>> ctx = ParserContext(backend=Backend.NEMO)
      >>> config1 = dict_to_config(data1, ctx=ctx)
      >>> config2 = dict_to_config(data2, ctx=ctx)  # Can reference config1's _id_s
  """
  parser = ConfigParser(backend=ctx.backend if ctx else backend)
  return parser.parse(d, ctx)
