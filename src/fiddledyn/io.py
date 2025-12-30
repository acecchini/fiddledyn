import yaml

from .core import ParserContext
from .parser import dict_to_config
from .serializer import config_to_dict


def load_yaml(file_path: str, ctx: ParserContext):
  with open(file_path, "r") as f:
    # yaml.safe_load returns dicts/lists
    # dict_to_config converts them to Config objects
    return dict_to_config(yaml.safe_load(f), ctx)


def dump_yaml(obj, file_path: str | None = None):
  data = config_to_dict(obj)
  yaml_str = yaml.dump(data, sort_keys=False, default_flow_style=False)
  if file_path:
    with open(file_path, "w") as f:
      f.write(yaml_str)
  else:
    return yaml_str
