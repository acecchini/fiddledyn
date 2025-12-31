from enum import StrEnum
import typing as tp


class Backend(StrEnum):
  NEMO = "nemo"
  FIDDLE = "fiddle"


class DeferredReference:
  """Placeholder for a reference that hasn't been resolved yet."""

  def __init__(self, name: str):
    self.name = name

  def __repr__(self):
    return f"<Ref: {self.name}>"


class ParserContext:
  def __init__(self, backend: Backend = Backend.NEMO):
    self.memo: dict[str, tp.Any] = {}  # For handling YAML anchors within a file (&id)
    self.registry = {}  # For handling global DAG references (_id_ / _ref_)
    self.backend = backend
