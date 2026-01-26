"""Tests for DAG resolution: ReferenceResolver, resolve_placeholders."""

import nemo_run as run
import pytest

from fiddledyn import (
  DeferredReference,
  ParserContext,
  dict_to_config,
  resolve_placeholders,
)
from fiddledyn.resolution import ReferenceResolver

from .conftest import Encoder, Model, NestedClass


class TestResolveBasic:
  """Basic tests for resolving DeferredReference objects."""

  def test_resolve_single_reference(self) -> None:
    registry = {"enc": run.Config(Encoder, vocab_size=1000)}
    data = {"model": DeferredReference("enc")}

    resolve_placeholders(data, registry)

    assert data["model"] is registry["enc"]

  def test_resolve_nested_reference(self) -> None:
    encoder = run.Config(Encoder)
    registry = {"enc": encoder}

    model = run.Config(Model, encoder=DeferredReference("enc"))
    resolve_placeholders(model, registry)

    assert model.encoder is encoder

  def test_resolve_in_list(self) -> None:
    enc1 = run.Config(Encoder, vocab_size=1000)
    enc2 = run.Config(Encoder, vocab_size=2000)
    registry = {"enc1": enc1, "enc2": enc2}

    data = [DeferredReference("enc1"), DeferredReference("enc2")]
    resolve_placeholders(data, registry)

    assert data[0] is enc1
    assert data[1] is enc2

  def test_missing_reference_raises(self) -> None:
    registry = {}
    data = {"model": DeferredReference("unknown")}

    with pytest.raises(ValueError, match="Reference 'unknown' not found"):
      resolve_placeholders(data, registry)


class TestResolveDAG:
  """Tests for resolving DAG structures."""

  def test_shared_reference_same_object(self) -> None:
    ctx = ParserContext()
    data = {
      "shared": {"_target_": "tests.conftest.Encoder", "_id_": "enc"},
      "m1": {"_target_": "tests.conftest.Model", "encoder": {"_ref_": "enc"}},
      "m2": {"_target_": "tests.conftest.Model", "encoder": {"_ref_": "enc"}},
    }

    result = dict_to_config(data, ctx=ctx)
    resolve_placeholders(result, ctx.registry)

    assert result["m1"].encoder is result["m2"].encoder
    assert result["m1"].encoder is result["shared"]

  def test_forward_reference_resolved(self) -> None:
    ctx = ParserContext()
    # Reference comes before definition in the dict
    data = {
      "user": {"_target_": "tests.conftest.Model", "encoder": {"_ref_": "enc"}},
      "enc": {"_target_": "tests.conftest.Encoder", "_id_": "enc"},
    }

    result = dict_to_config(data, ctx=ctx)
    # At this point, user.encoder is DeferredReference
    assert isinstance(result["user"].encoder, DeferredReference)

    resolve_placeholders(result, ctx.registry)
    # After resolution, it should be the actual encoder
    assert result["user"].encoder is result["enc"]

  def test_multiple_levels_of_refs(self) -> None:
    ctx = ParserContext()
    data = {
      "enc": {"_target_": "tests.conftest.Encoder", "_id_": "enc"},
      "model": {
        "_target_": "tests.conftest.Model",
        "_id_": "model",
        "encoder": {"_ref_": "enc"},
      },
      "wrapper": {
        "_target_": "tests.conftest.NestedClass",
        "child": {"_ref_": "model"},
      },
    }

    result = dict_to_config(data, ctx=ctx)
    resolve_placeholders(result, ctx.registry)

    assert result["wrapper"].child is result["model"]
    assert result["wrapper"].child.encoder is result["enc"]


class TestResolverClass:
  """Tests for ReferenceResolver class."""

  def test_resolver_resolve_method(self) -> None:
    resolver = ReferenceResolver()
    encoder = run.Config(Encoder)
    registry = {"enc": encoder}
    model = run.Config(Model, encoder=DeferredReference("enc"))

    resolver.resolve(model, registry)

    assert model.encoder is encoder

  def test_resolver_handles_cycles(self) -> None:
    # Create a structure that references itself
    resolver = ReferenceResolver()
    registry = {}

    config = run.Config(NestedClass, child=None, name="self")
    config.child = config  # Circular reference
    registry["self"] = config

    # Should not infinite loop
    resolver.resolve(config, registry)


class TestComplexScenarios:
  """Complex resolution scenarios."""

  def test_ref_in_args(self) -> None:

    ctx = ParserContext()
    data = {
      "enc": {"_target_": "tests.conftest.Encoder", "_id_": "enc"},
      "pipe": {"_target_": "tests.conftest.Pipeline", "_args_": [{"_ref_": "enc"}]},
    }

    result = dict_to_config(data, ctx=ctx)
    resolve_placeholders(result, ctx.registry)

    assert result["pipe"].__arguments__[0] is result["enc"]

  def test_multiple_refs_to_same_object(self) -> None:
    ctx = ParserContext()
    data = {
      "shared": {"_target_": "tests.conftest.SimpleClass", "_id_": "s", "x": 99},
      "list": [{"_ref_": "s"}, {"_ref_": "s"}, {"_ref_": "s"}],
    }

    result = dict_to_config(data, ctx=ctx)
    resolve_placeholders(result, ctx.registry)

    assert result["list"][0] is result["shared"]
    assert result["list"][1] is result["shared"]
    assert result["list"][2] is result["shared"]

  def test_ref_inside_nested_dict(self) -> None:
    ctx = ParserContext()
    data = {
      "enc": {"_target_": "tests.conftest.Encoder", "_id_": "enc"},
      "nested": {"level1": {"level2": {"ref": {"_ref_": "enc"}}}},
    }

    result = dict_to_config(data, ctx=ctx)
    resolve_placeholders(result, ctx.registry)

    assert result["nested"]["level1"]["level2"]["ref"] is result["enc"]
