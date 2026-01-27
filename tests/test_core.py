"""Tests for core types: Backend, ParserContext, DeferredReference, SerializationContext."""

from fiddledyn import Backend, DeferredReference, ParserContext
from fiddledyn.core import SerializationContext


class TestBackend:
  """Tests for Backend enum."""

  def test_backend_values(self) -> None:
    assert Backend.NEMO == "nemo"
    assert Backend.FIDDLE == "fiddle"

  def test_backend_from_string(self) -> None:
    assert Backend("nemo") == Backend.NEMO
    assert Backend("fiddle") == Backend.FIDDLE


class TestParserContext:
  """Tests for ParserContext."""

  def test_default_backend(self) -> None:
    ctx = ParserContext()
    assert ctx.backend == Backend.FIDDLE

  def test_explicit_nemo_backend(self) -> None:
    ctx = ParserContext(backend=Backend.NEMO)
    assert ctx.backend == Backend.NEMO

  def test_explicit_fiddle_backend(self) -> None:
    ctx = ParserContext(backend=Backend.FIDDLE)
    assert ctx.backend == Backend.FIDDLE

  def test_empty_memo_and_registry(self) -> None:
    ctx = ParserContext()
    assert ctx.memo == {}
    assert ctx.registry == {}

  def test_reset_clears_memo_keeps_registry(self) -> None:
    ctx = ParserContext()
    ctx.memo["key"] = "value"
    ctx.registry["id"] = "object"
    ctx.reset()
    assert ctx.memo == {}
    assert ctx.registry == {"id": "object"}


class TestDeferredReference:
  """Tests for DeferredReference placeholder."""

  def test_creation(self) -> None:
    ref = DeferredReference("my_id")
    assert ref.name == "my_id"

  def test_repr(self) -> None:
    ref = DeferredReference("test")
    assert repr(ref) == "<Ref: test>"

  def test_equality(self) -> None:
    ref1 = DeferredReference("id")
    ref2 = DeferredReference("id")
    ref3 = DeferredReference("other")
    assert ref1 == ref2
    assert ref1 != ref3

  def test_hashable(self) -> None:
    ref = DeferredReference("id")
    s = {ref}
    assert ref in s


class TestSerializationContext:
  """Tests for SerializationContext."""

  def test_creation(self) -> None:
    ctx = SerializationContext(ref_counts={1: 2}, include_defaults=True)
    assert ctx.ref_counts == {1: 2}
    assert ctx.include_defaults is True

  def test_assign_and_get_ref(self) -> None:
    ctx = SerializationContext(ref_counts={})
    obj_id = 12345
    assigned = ctx.assign_id(obj_id)
    assert assigned.startswith("obj_")
    assert ctx.get_ref(obj_id) == assigned

  def test_is_shared(self) -> None:
    ctx = SerializationContext(ref_counts={1: 1, 2: 3})
    assert ctx.is_shared(1) is False
    assert ctx.is_shared(2) is True

  def test_reset(self) -> None:
    ctx = SerializationContext(ref_counts={})
    ctx.assign_id(1)
    ctx.reset()
    assert ctx.get_ref(1) is None
