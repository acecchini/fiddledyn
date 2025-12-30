import fiddle as fdl
import nemo_run as run

from .core import DeferredReference


def resolve_placeholders(node, registry: dict, visited=None):
  """
  Pass 2: Swaps DeferredReference objects with real instances from registry.
  """
  if visited is None:
    visited = set()
  node_id = id(node)
  if node_id in visited:
    return
  visited.add(node_id)

  def resolve_val(val):
    if isinstance(val, DeferredReference):
      if val.name not in registry:
        raise ValueError(
          f"Reference '{val.name}' not found. IDs: {list(registry.keys())}"
        )
      return registry[val.name]

    if isinstance(val, (dict, list, run.Config, run.Partial, fdl.Config, fdl.Partial)):
      resolve_placeholders(val, registry, visited)
    return val

  if isinstance(node, dict):
    for k, v in node.items():
      node[k] = resolve_val(v)
  elif isinstance(node, list):
    for i, v in enumerate(node):
      node[i] = resolve_val(v)
  elif isinstance(node, (run.Config, run.Partial, fdl.Config, fdl.Partial)):
    for k, v in node.__arguments__.items():
      node.__arguments__[k] = resolve_val(v)
