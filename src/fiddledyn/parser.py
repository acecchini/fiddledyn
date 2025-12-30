import fiddle as fdl
import nemo_run as run

from .core import Backend, DeferredReference, ParserContext
from .utils import resolve_target


def dict_to_config(data: dict, ctx: ParserContext):
  """
  Recursively converts a dictionary to a Config object (NeMo or Fiddle).
  """
  # 1. Check Memoization (DAG support)
  obj_id = id(data)
  if obj_id in ctx.memo:
    return ctx.memo[obj_id]

  # 2. Handle Primitives (Leaf nodes)
  if not isinstance(data, dict):
    return data

  # 3. Handle Special Keys (_ref_)
  if "_ref_" in data:
    ref_name = data["_ref_"]
    if ref_name not in ctx.registry:
      # Return DeferredReference for Pass 2 resolution
      return DeferredReference(ref_name)
    return ctx.registry[ref_name]

  # 4. Handle Config Objects (_target_)
  if "_target_" in data:
    # 4a. Resolve Target Class/Function
    target_str = data.pop("_target_")
    target_cls = resolve_target(target_str)

    # 4b. Extract Metadata
    register_as = data.pop("_id_", None)
    positional_args = data.pop("_args_", [])

    # 4c. Recurse on children (Keywords)
    kwargs = {k: dict_to_config(v, ctx) for k, v in data.items()}

    # 4d. Recurse on children (Positionals)
    args = [dict_to_config(a, ctx) for a in positional_args]

    # 5. Build the Config Object
    # We explicitly handle the backend here to ensure bind_args=False is passed correctly.
    if ctx.backend == Backend.NEMO:
      cfg = run.Config(target_cls, *args, bind_args=False, **kwargs)
    else:
      cfg = fdl.Config(target_cls, *args, **kwargs)

    # 6. Register in Memo (for recursion within this file)
    ctx.memo[obj_id] = cfg

    # 7. Register in Global Registry (for DAGs across files)
    if register_as:
      ctx.registry[register_as] = cfg

    return cfg

  # 5. Handle Standard Dictionaries (recurse deeply)
  # If no _target_, it's just a dict of configs/primitives
  new_dict = {k: dict_to_config(v, ctx) for k, v in data.items()}
  ctx.memo[obj_id] = new_dict
  return new_dict
