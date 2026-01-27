"""Tests for parsing: ConfigParser, dict_to_config, and all special keys."""

import fiddle as fdl
import nemo_run as run

from fiddledyn import Backend, DeferredReference, ParserContext, dict_to_config
from fiddledyn.parsing import ConfigParser

from .conftest import Decoder, Encoder, Factory, NestedClass, SimpleClass


class TestBasicParsing:
  """Tests for basic dictionary to Config conversion."""

  def test_parse_simple_dict(self) -> None:
    data = {"_target_": "tests.conftest.SimpleClass", "x": 42, "y": "hello"}
    result = dict_to_config(data)
    assert result.__fn_or_cls__ == SimpleClass
    assert result.x == 42
    assert result.y == "hello"

  def test_parse_nested_dict(self) -> None:
    data = {
      "_target_": "tests.conftest.NestedClass",
      "child": {"_target_": "tests.conftest.SimpleClass", "x": 1},
      "name": "parent",
    }
    result = dict_to_config(data)
    assert result.__fn_or_cls__ == NestedClass
    assert result.child.__fn_or_cls__ == SimpleClass
    assert result.child.x == 1

  def test_parse_list_of_configs(self) -> None:
    data = [
      {"_target_": "tests.conftest.SimpleClass", "x": 1},
      {"_target_": "tests.conftest.SimpleClass", "x": 2},
    ]
    result = dict_to_config(data)
    assert len(result) == 2
    assert result[0].x == 1
    assert result[1].x == 2

  def test_parse_primitives_unchanged(self) -> None:
    assert dict_to_config(42) == 42
    assert dict_to_config("hello") == "hello"
    assert dict_to_config([1, 2, 3]) == [1, 2, 3]

  def test_parse_plain_dict_without_target(self) -> None:
    data = {"key": "value", "nested": {"a": 1}}
    result = dict_to_config(data)
    assert result == {"key": "value", "nested": {"a": 1}}


class TestBackendSelection:
  """Tests for NEMO vs FIDDLE backend."""

  def test_nemo_backend_creates_run_config(self) -> None:
    data = {"_target_": "tests.conftest.SimpleClass", "x": 1}
    result = dict_to_config(data, backend=Backend.NEMO)
    assert isinstance(result, run.Config)

  def test_fiddle_backend_creates_fdl_config(self) -> None:
    data = {"_target_": "tests.conftest.SimpleClass", "x": 1}
    result = dict_to_config(data, backend=Backend.FIDDLE)
    assert isinstance(result, fdl.Config)

  def test_default_backend_is_fiddle(self) -> None:
    data = {"_target_": "tests.conftest.SimpleClass", "x": 1}
    result = dict_to_config(data)
    assert isinstance(result, fdl.Config)

  def test_context_backend_overrides_parameter(self) -> None:
    ctx = ParserContext(backend=Backend.FIDDLE)
    data = {"_target_": "tests.conftest.SimpleClass", "x": 1}
    result = dict_to_config(data, backend=Backend.NEMO, ctx=ctx)
    # Context backend takes precedence
    assert isinstance(result, fdl.Config)


class TestPartialParsing:
  """Tests for _partial_: true."""

  def test_partial_creates_partial_object(self) -> None:
    data = {"_target_": "tests.conftest.Optimizer", "_partial_": True, "lr": 0.01}
    result = dict_to_config(data)
    assert isinstance(result, fdl.Partial)
    assert result.lr == 0.01

  def test_partial_false_creates_config(self) -> None:
    data = {"_target_": "tests.conftest.Optimizer", "_partial_": False, "lr": 0.01}
    result = dict_to_config(data)
    assert isinstance(result, fdl.Config)
    assert not isinstance(result, fdl.Partial)

  def test_partial_with_nemo_backend(self) -> None:
    data = {"_target_": "tests.conftest.Optimizer", "_partial_": True, "lr": 0.01}
    result = dict_to_config(data, backend=Backend.NEMO)
    assert isinstance(result, run.Partial)


class TestCallFalseParsing:
  """Tests for _call_: false (raw class references)."""

  def test_call_false_returns_class(self) -> None:
    data = {"_target_": "tests.conftest.Encoder", "_call_": False}
    result = dict_to_config(data)
    assert result is Encoder

  def test_call_false_in_nested_config(self) -> None:
    data = {
      "_target_": "tests.conftest.Factory",
      "cls": {"_target_": "tests.conftest.Decoder", "_call_": False},
    }
    result = dict_to_config(data)
    assert result.__fn_or_cls__ == Factory
    assert result.cls is Decoder

  def test_call_true_default(self) -> None:
    data = {"_target_": "tests.conftest.Encoder", "vocab_size": 1000}
    result = dict_to_config(data)
    assert isinstance(result, fdl.Config)
    assert result.__fn_or_cls__ == Encoder


class TestArgsParsing:
  """Tests for _args_ positional arguments."""

  def test_args_simple(self) -> None:
    data = {"_target_": "tests.conftest.PositionalArgs", "_args_": [10, 20], "c": 30}
    result = dict_to_config(data)
    assert result.__arguments__[0] == 10
    assert result.__arguments__[1] == 20
    assert result.c == 30

  def test_args_with_nested_config(self) -> None:
    data = {
      "_target_": "tests.conftest.Pipeline",
      "_args_": [{"_target_": "tests.conftest.Encoder", "vocab_size": 5000}],
      "name": "test",
    }
    result = dict_to_config(data)
    stage = result.__arguments__[0]
    assert stage.__fn_or_cls__ == Encoder
    assert stage.vocab_size == 5000

  def test_args_with_call_false(self) -> None:
    data = {
      "_target_": "tests.conftest.Pipeline",
      "_args_": [{"_target_": "tests.conftest.Encoder", "_call_": False}],
    }
    result = dict_to_config(data)
    assert result.__arguments__[0] is Encoder


class TestDAGParsing:
  """Tests for _id_ and _ref_ DAG references."""

  def test_id_registers_in_context(self) -> None:
    ctx = ParserContext()
    data = {"_target_": "tests.conftest.Encoder", "_id_": "enc", "vocab_size": 1000}
    result = dict_to_config(data, ctx=ctx)
    assert "enc" in ctx.registry
    assert ctx.registry["enc"] is result

  def test_ref_resolves_from_registry(self) -> None:
    ctx = ParserContext()
    # First parse the definition
    data1 = {"_target_": "tests.conftest.Encoder", "_id_": "enc"}
    enc = dict_to_config(data1, ctx=ctx)
    # Then parse the reference
    data2 = {"_ref_": "enc"}
    result = dict_to_config(data2, ctx=ctx)
    assert result is enc

  def test_ref_creates_deferred_when_not_found(self) -> None:
    ctx = ParserContext()
    data = {"_ref_": "unknown_id"}
    result = dict_to_config(data, ctx=ctx)
    assert isinstance(result, DeferredReference)
    assert result.name == "unknown_id"

  def test_forward_reference_creates_deferred(self) -> None:
    ctx = ParserContext()
    # Reference before definition
    data = {
      "model": {"_target_": "tests.conftest.Model", "encoder": {"_ref_": "shared_enc"}},
      "shared_enc": {"_target_": "tests.conftest.Encoder", "_id_": "shared_enc"},
    }
    result = dict_to_config(data, ctx=ctx)
    # Before resolution, encoder is DeferredReference
    assert isinstance(result["model"].encoder, DeferredReference)


class TestConfigParser:
  """Tests for ConfigParser class."""

  def test_parser_with_default_backend(self) -> None:
    parser = ConfigParser()
    assert parser.backend == Backend.FIDDLE

  def test_parser_with_nemo_backend(self) -> None:
    parser = ConfigParser(backend=Backend.NEMO)
    assert parser.backend == Backend.NEMO

  def test_parser_with_fiddle_backend(self) -> None:
    parser = ConfigParser(backend=Backend.FIDDLE)
    assert parser.backend == Backend.FIDDLE

  def test_parser_parse_method(self) -> None:
    parser = ConfigParser()
    data = {"_target_": "tests.conftest.SimpleClass", "x": 1}
    result = parser.parse(data)
    assert result.__fn_or_cls__ == SimpleClass

  def test_parser_with_shared_context(self) -> None:
    parser = ConfigParser()
    ctx = ParserContext()

    data1 = {"_target_": "tests.conftest.Encoder", "_id_": "enc"}
    parser.parse(data1, ctx)

    data2 = {"_ref_": "enc"}
    result = parser.parse(data2, ctx)
    assert result is ctx.registry["enc"]


class TestEdgeCases:
  """Edge case tests for parsing."""

  def test_empty_dict(self) -> None:
    result = dict_to_config({})
    assert result == {}

  def test_none_value(self) -> None:
    data = {"_target_": "tests.conftest.Model", "encoder": None, "decoder": None}
    config = dict_to_config(data)
    # Encoder is required, but None should pass through
    # (actual validation happens at build time)
    assert config.encoder is None
    assert config.decoder is None

  def test_mixed_list_content(self) -> None:
    data = [{"_target_": "tests.conftest.SimpleClass", "x": 1}, "string", 42, None]
    result = dict_to_config(data)
    assert result[0].__fn_or_cls__ == SimpleClass
    assert result[1] == "string"
    assert result[2] == 42
    assert result[3] is None

  def test_deeply_nested_structure(self) -> None:
    data = {
      "_target_": "tests.conftest.Trainer",
      "model": {
        "_target_": "tests.conftest.Model",
        "encoder": {"_target_": "tests.conftest.Encoder", "vocab_size": 10000},
      },
      "optimizer": {"_target_": "tests.conftest.Optimizer", "lr": 0.001},
    }
    result = dict_to_config(data)
    assert result.model.encoder.vocab_size == 10000
    assert result.optimizer.lr == 0.001
