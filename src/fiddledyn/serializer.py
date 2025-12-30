import collections
import inspect
from typing import Any, Dict, Optional, Set

import fiddle as fdl
import nemo_run as run


def config_to_dict(cfg: Any) -> Any:
  """
  Serializes a Config to a dictionary with smart DAG detection.
  Pass 1: Counts references.
  Pass 2: Serializes, adding _id_ only where needed.
  """
  # --- Pass 1: Count References ---
  ref_counts = collections.defaultdict(int)
  _tally_references(cfg, ref_counts, set())

  # --- Pass 2: Serialize ---
  ctx = SerializationContext(ref_counts)
  return _serialize_recursive(cfg, ctx)


class SerializationContext:
  def __init__(self, ref_counts):
    self.ref_counts = ref_counts
    self.memo: Dict[int, str] = {}  # id(obj) -> assigned_string_id
    self.counter = 0

  def get_ref(self, obj_id: int) -> Optional[str]:
    return self.memo.get(obj_id)

  def assign_id(self, obj_id: int) -> str:
    self.counter += 1
    new_id = f"obj_{self.counter}"
    self.memo[obj_id] = new_id
    return new_id


def _tally_references(cfg: Any, counts: Dict[int, int], visited_ids: Set[int]):
  """Recursively counts how many times each Config object appears."""
  if isinstance(cfg, (list, tuple)):
    for item in cfg:
      _tally_references(item, counts, visited_ids)
    return

  if isinstance(cfg, dict):
    for value in cfg.values():
      _tally_references(value, counts, visited_ids)
    return

  # Only track Fiddle/NeMo Configs
  if not isinstance(cfg, (run.Config, run.Partial, fdl.Config, fdl.Partial)):
    return

  obj_id = id(cfg)
  counts[obj_id] += 1

  if obj_id in visited_ids:
    return
  visited_ids.add(obj_id)

  # Recurse into children
  for arg_val in cfg.__arguments__.values():
    _tally_references(arg_val, counts, visited_ids)


def _serialize_recursive(cfg: Any, ctx: SerializationContext) -> Any:
  # 1. Handle Containers
  if isinstance(cfg, (list, tuple)):
    return [_serialize_recursive(x, ctx) for x in cfg]
  if isinstance(cfg, dict):
    return {k: _serialize_recursive(v, ctx) for k, v in cfg.items()}

  # 2. Handle Primitives
  if not isinstance(cfg, (run.Config, run.Partial, fdl.Config, fdl.Partial)):
    return cfg

  # 3. Handle DAGs (Shared Objects)
  obj_id = id(cfg)
  count = ctx.ref_counts[obj_id]

  # Track the ID if we are defining a shared object for the first time
  current_id: Optional[str] = None

  if count > 1:
    existing_id = ctx.get_ref(obj_id)
    if existing_id:
      # We have already defined this object. Return a reference.
      return {"_ref_": existing_id}

    # First time seeing this shared object. Assign and capture the ID.
    current_id = ctx.assign_id(obj_id)

  # 4. Resolve Target
  fn_or_cls = cfg.__fn_or_cls__
  module = fn_or_cls.__module__
  qualname = fn_or_cls.__qualname__

  target_path = (
    f"{module}.{qualname}" if module not in ("builtins", "__main__") else qualname
  )
  if module == "__main__":
    target_path = f"__main__.{qualname}"

  output: Dict[str, Any] = {"_target_": target_path}

  # Add _id_ ONLY if we captured one (meaning it's shared and this is the definition)
  if current_id is not None:
    output["_id_"] = current_id

  # 5. Extract Arguments
  all_args = cfg.__arguments__
  try:
    sig = inspect.signature(fn_or_cls)
    pos_args = []
    kw_args = {}
    pos_index = 0

    for name, param in sig.parameters.items():
      val = None

      if param.kind == inspect.Parameter.POSITIONAL_ONLY:
        if pos_index in all_args:
          val = _serialize_recursive(all_args[pos_index], ctx)
          pos_args.append(val)
        pos_index += 1
      else:
        if name in all_args:
          val = _serialize_recursive(all_args[name], ctx)
          kw_args[name] = val

    if pos_args:
      output["_args_"] = pos_args
    output.update(kw_args)

  except (ValueError, TypeError):
    # Fallback
    output.update({str(k): _serialize_recursive(v, ctx) for k, v in all_args.items()})

  return output
