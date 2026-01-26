"""Tests for round-trip: Config -> dict -> Config preservation.

These tests verify that configurations survive serialization and deserialization
while maintaining semantic equivalence.
"""

from pathlib import Path

import nemo_run as run

from fiddledyn import (
  Backend,
  ParserContext,
  config_to_dict,
  dict_to_config,
  dump_yaml,
  load_yaml,
  resolve_placeholders,
)

from .conftest import (
  Decoder,
  Encoder,
  Factory,
  Model,
  Optimizer,
  Pipeline,
  PositionalArgs,
  SimpleClass,
  Trainer,
)


class TestDictRoundTrip:
  """Tests for dict_to_config -> config_to_dict -> dict_to_config."""

  def test_simple_roundtrip(self) -> None:
    original = run.Config(SimpleClass, x=42, y="test")
    as_dict = config_to_dict(original)
    restored = dict_to_config(as_dict)

    assert restored.x == original.x
    assert restored.y == original.y

  def test_nested_roundtrip(self) -> None:
    encoder = run.Config(Encoder, vocab_size=1000, hidden_dim=128)
    original = run.Config(Model, encoder=encoder, dropout=0.2)

    as_dict = config_to_dict(original)
    restored = dict_to_config(as_dict)

    assert restored.encoder.vocab_size == 1000
    assert restored.encoder.hidden_dim == 128
    assert restored.dropout == 0.2

  def test_partial_roundtrip(self) -> None:
    original = run.Partial(Optimizer, lr=0.01)
    as_dict = config_to_dict(original)
    restored = dict_to_config(as_dict)

    assert isinstance(restored, run.Partial)
    assert restored.lr == original.lr

  def test_call_false_roundtrip(self) -> None:
    original = run.Config(Factory, cls=Encoder)
    as_dict = config_to_dict(original)

    # Verify _call_: false is in dict
    assert as_dict["cls"]["_call_"] is False

    restored = dict_to_config(as_dict)
    assert restored.cls is Encoder

  def test_positional_args_roundtrip(self) -> None:
    original = run.Config(PositionalArgs, 10, 20, c=30)
    as_dict = config_to_dict(original)

    # Verify _args_ is preserved
    assert as_dict["_args_"] == [10, 20]
    assert as_dict["c"] == 30

    restored = dict_to_config(as_dict)
    assert getattr(restored, "__arguments__", [])[0] == 10
    assert getattr(restored, "__arguments__", [])[1] == 20
    assert restored.c == 30

  def test_dag_roundtrip(self) -> None:
    # Shared encoder between two models
    shared = run.Config(Encoder, vocab_size=5000)
    m1 = run.Config(Model, encoder=shared)
    m2 = run.Config(Model, encoder=shared)
    data = {"m1": m1, "m2": m2}

    as_dict = config_to_dict(data)

    # Verify one has _id_, other has _ref_
    enc1 = as_dict["m1"]["encoder"]
    enc2 = as_dict["m2"]["encoder"]
    has_id = "_id_" in enc1 or "_id_" in enc2
    has_ref = "_ref_" in enc1 or "_ref_" in enc2
    assert has_id and has_ref

    # Restore
    ctx = ParserContext()
    restored = dict_to_config(as_dict, ctx=ctx)
    resolve_placeholders(restored, ctx.registry)

    # Should share the same object
    assert restored["m1"].encoder is restored["m2"].encoder


class TestYamlRoundTrip:
  """Tests for load_yaml -> dump_yaml -> load_yaml."""

  def test_basic_yaml_roundtrip(
    self, fixtures_dir: Path, tmp_path: Path, nemo_ctx: ParserContext
  ) -> None:
    original = load_yaml(str(fixtures_dir / "basic.yaml"), nemo_ctx)

    output = tmp_path / "output.yaml"
    dump_yaml(original, str(output))

    ctx2 = ParserContext()
    restored = load_yaml(str(output), ctx2)

    assert restored.x == original.x
    assert restored.y == original.y

  def test_nested_yaml_roundtrip(
    self, fixtures_dir: Path, tmp_path: Path, nemo_ctx: ParserContext
  ) -> None:
    original = load_yaml(str(fixtures_dir / "nested.yaml"), nemo_ctx)

    output = tmp_path / "output.yaml"
    dump_yaml(original, str(output))

    ctx2 = ParserContext()
    restored = load_yaml(str(output), ctx2)

    assert restored.encoder.vocab_size == original.encoder.vocab_size
    assert restored.dropout == original.dropout

  def test_partial_yaml_roundtrip(
    self, fixtures_dir: Path, tmp_path: Path, nemo_ctx: ParserContext
  ) -> None:
    original = load_yaml(str(fixtures_dir / "partial.yaml"), nemo_ctx)
    assert isinstance(original, run.Partial)

    output = tmp_path / "output.yaml"
    dump_yaml(original, str(output))

    ctx2 = ParserContext()
    restored = load_yaml(str(output), ctx2)

    assert isinstance(restored, run.Partial)
    assert restored.lr == original.lr

  def test_dag_yaml_roundtrip(
    self, fixtures_dir: Path, tmp_path: Path, nemo_ctx: ParserContext
  ) -> None:
    original = load_yaml(str(fixtures_dir / "dag.yaml"), nemo_ctx)
    resolve_placeholders(original, nemo_ctx.registry)

    output = tmp_path / "output.yaml"
    dump_yaml(original, str(output))

    ctx2 = ParserContext()
    restored = load_yaml(str(output), ctx2)
    resolve_placeholders(restored, ctx2.registry)

    # Both models should share the same encoder after restoration
    assert restored["model1"].encoder is restored["model2"].encoder


class TestBackendRoundTrip:
  """Tests for round-trip with different backends."""

  def test_fiddle_roundtrip(self) -> None:
    import fiddle as fdl

    original = fdl.Config(SimpleClass, x=42, y="fiddle")
    as_dict = config_to_dict(original)
    restored = dict_to_config(as_dict, backend=Backend.FIDDLE)

    assert isinstance(restored, fdl.Config)
    assert restored.x == 42
    assert restored.y == "fiddle"

  def test_fiddle_partial_roundtrip(self) -> None:
    import fiddle as fdl

    original = fdl.Partial(Optimizer, lr=0.05)
    as_dict = config_to_dict(original)

    assert as_dict["_partial_"] is True

    restored = dict_to_config(as_dict, backend=Backend.FIDDLE)
    assert isinstance(restored, fdl.Partial)
    assert restored.lr == 0.05


class TestComplexRoundTrip:
  """Tests for complex configurations."""

  def test_trainer_roundtrip(self) -> None:
    encoder = run.Config(Encoder, vocab_size=50000, hidden_dim=512)
    decoder = run.Config(Decoder, vocab_size=50000, hidden_dim=512)
    model = run.Config(Model, encoder=encoder, decoder=decoder, dropout=0.15)
    optimizer = run.Config(Optimizer, lr=0.0001, weight_decay=0.01)
    original = run.Config(Trainer, model=model, optimizer=optimizer, max_epochs=100)

    as_dict = config_to_dict(original)
    restored = dict_to_config(as_dict)

    assert restored.model.encoder.vocab_size == 50000
    assert restored.model.encoder.hidden_dim == 512
    assert restored.model.decoder.vocab_size == 50000
    assert restored.model.dropout == 0.15
    assert restored.optimizer.lr == 0.0001
    assert restored.max_epochs == 100

  def test_mixed_features_roundtrip(self) -> None:
    # Config with partial, args, and call_false
    shared = run.Config(Encoder, vocab_size=1000)
    factory = run.Config(Factory, cls=Model)  # _call_: false
    partial_opt = run.Partial(Optimizer, lr=0.01)
    pipeline = run.Config(Pipeline, shared, name="test")  # _args_

    data = {
      "shared": shared,
      "factory": factory,
      "partial": partial_opt,
      "pipeline": pipeline,
    }

    as_dict = config_to_dict(data)

    # Verify special keys
    assert as_dict["factory"]["cls"]["_call_"] is False
    assert as_dict["partial"]["_partial_"] is True
    assert "_args_" in as_dict["pipeline"]

    # Restore
    ctx = ParserContext()
    restored = dict_to_config(as_dict, ctx=ctx)
    resolve_placeholders(restored, ctx.registry)

    assert restored["factory"].cls is Model
    assert isinstance(restored["partial"], run.Partial)
    assert restored["partial"].lr == 0.01

  def test_include_defaults_roundtrip(self) -> None:
    # Config with default values not explicitly set
    original = run.Config(Encoder, vocab_size=1000)  # hidden_dim=256 is default

    # Serialize with defaults included
    as_dict = config_to_dict(original, include_defaults=True)
    assert as_dict["hidden_dim"] == 256
    assert as_dict["num_layers"] == 4

    # Restore - defaults should now be explicit
    restored = dict_to_config(as_dict)
    assert restored.vocab_size == 1000
    assert restored.hidden_dim == 256
    assert restored.num_layers == 4
