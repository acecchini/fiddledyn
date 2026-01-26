"""Deferred reference placeholder for DAG resolution.

This module provides the DeferredReference class, which acts as a placeholder
when a _ref_ reference is encountered before the corresponding _id_ definition.
"""


class DeferredReference:
  """Placeholder for a reference that hasn't been resolved yet.

  When parsing YAML with DAG references (_ref_), if the referenced _id_
  hasn't been defined yet (forward reference), a DeferredReference is
  created as a placeholder. Later, resolve_placeholders() swaps these
  placeholders with the actual objects.

  Attributes:
      name: The reference identifier (the value of _ref_ in YAML).

  Example YAML with forward reference:
      model:
        _target_: Model
        encoder:
          _ref_: shared_encoder  # DeferredReference created here

      shared_encoder:
        _target_: Encoder
        _id_: shared_encoder
        vocab_size: 50000

  After parsing but before resolution, model.encoder would be a
  DeferredReference with name="shared_encoder". After resolve_placeholders(),
  it becomes the actual Encoder config.
  """

  __slots__ = ("name",)

  def __init__(self, name: str) -> None:
    """Initialize a deferred reference.

    Args:
        name: The reference identifier to look up during resolution.
    """
    self.name = name

  def __repr__(self) -> str:
    """Return a string representation for debugging."""
    return f"<Ref: {self.name}>"

  def __eq__(self, other: object) -> bool:
    """Check equality based on reference name."""
    return isinstance(other, DeferredReference) and self.name == other.name

  def __hash__(self) -> int:
    """Allow use in sets and dict keys."""
    return hash(self.name)
