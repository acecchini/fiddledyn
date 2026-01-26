import collections
import inspect
from typing import Any

import fiddle as fdl
import nemo_run as run
import yaml


def config_to_dict(cfg: Any, include_defaults: bool = False) -> Any:
  ref_counts: dict[int, int] = collections.defaultdict(int)
  _tally_references(cfg, ref_counts, set(), include_defaults)

  ctx = SerializationContext(ref_counts, include_defaults)
  return _serialize_recursive(cfg, ctx)


class SerializationContext:
  def __init__(self, ref_counts: dict[int, int], include_defaults: bool):
    self.ref_counts = ref_counts
    self.include_defaults = include_defaults
    self.memo: dict[int, str] = {}
    self.counter = 0

  def get_ref(self, obj_id: int) -> str | None:
    return self.memo.get(obj_id)

  def assign_id(self, obj_id: int) -> str:
    self.counter += 1
    new_id = f"obj_{self.counter}"
    self.memo[obj_id] = new_id
    return new_id


def _tally_references(
  cfg: Any, counts: dict[int, int], visited_ids: set[int], include_defaults: bool
) -> None:
  if isinstance(cfg, (list, tuple)):
    for item in cfg:
      _tally_references(item, counts, visited_ids, include_defaults)
    return
  if isinstance(cfg, dict):
    for value in cfg.values():
      _tally_references(value, counts, visited_ids, include_defaults)
    return
  if not isinstance(cfg, (run.Config, run.Partial, fdl.Config, fdl.Partial)):
    return

  obj_id = id(cfg)
  counts[obj_id] += 1
  if obj_id in visited_ids:
    return
  visited_ids.add(obj_id)

  for arg_val in cfg.__arguments__.values():
    _tally_references(arg_val, counts, visited_ids, include_defaults)

  if include_defaults:
    try:
      sig = inspect.signature(cfg.__fn_or_cls__)
      pos_index = 0
      all_args = cfg.__arguments__
      for name, param in sig.parameters.items():
        is_present = False
        if param.kind == inspect.Parameter.POSITIONAL_ONLY:
          if pos_index in all_args:
            is_present = True
          pos_index += 1
        elif name in all_args:
          is_present = True

        if not is_present and param.default is not inspect.Parameter.empty:
          _tally_references(param.default, counts, visited_ids, include_defaults)
    except (ValueError, TypeError):
      pass


def _serialize_recursive(cfg: Any, ctx: SerializationContext) -> Any:
  if isinstance(cfg, (list, tuple)):
    return [_serialize_recursive(x, ctx) for x in cfg]
  if isinstance(cfg, dict):
    return {k: _serialize_recursive(v, ctx) for k, v in cfg.items()}
  if (
    inspect.isfunction(cfg)
    or inspect.isbuiltin(cfg)
    or inspect.ismethod(cfg)
    or inspect.isclass(cfg)
  ):
    # For builtin functions and methods with module/name, store as a resolvable reference
    if hasattr(cfg, "__module__") and hasattr(cfg, "__name__"):
      # Store module path and function name so it can be resolved later
      # return fdl.Config(f'{value.__module__}.{value.__name__}')
      return {"_target_": f"{cfg.__module__}.{cfg.__name__}", "_call_": False}
  if not isinstance(cfg, (run.Config, run.Partial, fdl.Config, fdl.Partial)):
    return cfg

  obj_id = id(cfg)
  count = ctx.ref_counts[obj_id]
  current_id: str | None = None

  if count > 1:
    existing_id = ctx.get_ref(obj_id)
    if existing_id:
      return {"_ref_": existing_id}
    current_id = ctx.assign_id(obj_id)

  fn_or_cls = cfg.__fn_or_cls__
  module = fn_or_cls.__module__
  qualname = fn_or_cls.__qualname__
  target_path = (
    f"{module}.{qualname}" if module not in ("builtins", "__main__") else qualname
  )
  if module == "__main__":
    target_path = f"__main__.{qualname}"

  output: dict[str, Any] = {"_target_": target_path}
  if current_id is not None:
    output["_id_"] = current_id

  if isinstance(cfg, (run.Partial, fdl.Partial)):
    output["_partial_"] = True

  # Handle _call_: False if this was a raw object reference that we serialized?
  # NOTE: Currently Fiddle configs don't store "_call_" state.
  # If the object is a Config, it implies _call_=True.

  all_args = cfg.__arguments__
  try:
    sig = inspect.signature(fn_or_cls)
    pos_args = []
    kw_args = {}
    pos_index = 0
    consumed_keys = set()

    for name, param in sig.parameters.items():
      val = None
      has_value = False

      if param.kind == inspect.Parameter.POSITIONAL_ONLY:
        if pos_index in all_args:
          val = all_args[pos_index]
          has_value = True
          consumed_keys.add(pos_index)
      elif param.kind == inspect.Parameter.VAR_KEYWORD:
        continue
      elif param.kind == inspect.Parameter.VAR_POSITIONAL:
        continue
      elif name in all_args:
        val = all_args[name]
        has_value = True
        consumed_keys.add(name)

      if not has_value and ctx.include_defaults:
        if param.default is not inspect.Parameter.empty:
          val = param.default
          has_value = True

      if has_value:
        serialized_val = _serialize_recursive(val, ctx)
        if param.kind == inspect.Parameter.POSITIONAL_ONLY:
          if pos_index == len(pos_args):
            pos_args.append(serialized_val)
        else:
          kw_args[name] = serialized_val

      if param.kind == inspect.Parameter.POSITIONAL_ONLY:
        pos_index += 1

    for key, val in all_args.items():
      if key not in consumed_keys:
        if isinstance(key, str):
          kw_args[key] = _serialize_recursive(val, ctx)

    if pos_args:
      output["_args_"] = pos_args
    output.update(kw_args)

  except (ValueError, TypeError):
    output.update({str(k): _serialize_recursive(v, ctx) for k, v in all_args.items()})

  return output


def dump_yaml(
  cfg: Any, file_path: str | None = None, include_defaults: bool = False
) -> str | None:
  data = config_to_dict(cfg, include_defaults=include_defaults)
  yaml_str = yaml.dump(data, sort_keys=False, default_flow_style=None)
  if file_path:
    with open(file_path, "w") as f:
      f.write(yaml_str)
    return None
  else:
    return yaml_str
