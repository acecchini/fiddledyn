import typing as tp

import fiddle as fdl
import nemo_run as run

from .core import Backend, DeferredReference, ParserContext
from .utils import resolve_target


def dict_to_config(
  d: dict[str, tp.Any] | tp.Any,
  backend: Backend = Backend.NEMO,
  ctx: ParserContext | None = None,
) -> tp.Any:
  """
  Public API: Converts a dictionary to a Config object.

  Args:
      d: The dictionary or value to convert.
      backend: The backend to use if creating a new context (NEMO or FIDDLE).
      ctx: An existing ParserContext. If provided, 'backend' is ignored and
           state (memo/registry) is shared.
  """
  if ctx is None:
    ctx = ParserContext(backend)

  return _parse_recursive(d, ctx)


def _parse_recursive(d: tp.Any, ctx: ParserContext) -> tp.Any:
  """Internal recursive worker."""
  # 1. Handle Lists
  if isinstance(d, list):
    return [_parse_recursive(x, ctx) for x in d]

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
    if hasattr(ctx, "registry") and ref_id in ctx.registry:
      return ctx.registry[ref_id]

    # C. Defer Resolution
    return DeferredReference(ref_id)

  # Handle _pause_ token
  if "_pause_" in d and d["_pause_"]:
    del d["_pause_"]
    return d

  # 4. Recursive parsing of children (Copy dict to avoid mutating source)
  parsed_args = {}
  for k, v in d.items():
    # Skip special keys
    if k in ("_target_", "_id_", "_call_", "_partial_", "_args_"):
      continue
    parsed_args[k] = _parse_recursive(v, ctx)

  # 5. Handle Regular Dictionaries (No _target_)
  if "_target_" not in d:
    for k in ("_id_", "_call_", "_partial_", "_args_"):
      if k in d:
        parsed_args[k] = _parse_recursive(d[k], ctx)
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
    pos_args = []
    if "_args_" in d:
      raw_args = d["_args_"]
      if isinstance(raw_args, list):
        pos_args = [_parse_recursive(x, ctx) for x in raw_args]

    # E. Build Config/Partial
    is_partial = d.get("_partial_", False)

    # [FIX] Handle collision for meta-configs (Config of a Config)
    # The Config constructor's first arg is named 'fn_or_cls'.
    # If we pass 'fn_or_cls' as a kwarg, it collides with the positional target.
    explicit_fn_or_cls_arg = None
    if "fn_or_cls" in parsed_args:
      explicit_fn_or_cls_arg = parsed_args.pop("fn_or_cls")

    if ctx.backend == Backend.NEMO:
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
    if hasattr(ctx, "registry"):
      ctx.registry[obj_id] = obj

  return obj
