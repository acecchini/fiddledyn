import typing as tp

import yaml

from .core import ParserContext
from .parser import dict_to_config
from .serializer import config_to_dict


def load_yaml(file_path: str, ctx: ParserContext) -> tp.Any:
  with open(file_path, "r") as f:
    # Pass ctx as a keyword argument to reuse the context
    return dict_to_config(yaml.safe_load(f), ctx=ctx)


def dump_yaml(
  obj: tp.Any, file_path: str | None = None, include_defaults: bool = False
) -> str | None:
  data = config_to_dict(obj, include_defaults=include_defaults)
  yaml_str = yaml.dump(data, sort_keys=False, default_flow_style=None)
  if file_path:
    with open(file_path, "w") as f:
      f.write(yaml_str)
    return None
  else:
    return yaml_str
