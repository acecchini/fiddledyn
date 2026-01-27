"""Tests for complex mixed feature scenarios.

These tests verify that all features work correctly when combined:
- _partial_ + _ref_ (partial with shared references)
- _call_: false + _ref_ (class references with sharing)
- _args_ + _ref_ (positional args with references)
- _partial_ + _call_: false + _ref_ + _args_ (all features combined)
- Include defaults with complex DAGs
- YAML round-trip with all features
"""

from pathlib import Path

import fiddle as fdl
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

from .conftest import Decoder, Encoder, Factory, Model, Optimizer, Pipeline, Trainer


class TestPartialWithReferences:
  """Tests for _partial_ combined with _id_/_ref_ (default Fiddle backend)."""

  def test_partial_with_shared_reference(self) -> None:
    """Partial config referencing a shared object."""
    ctx = ParserContext()
    data = {
      "shared_lr": 0.001,
      "opt1": {
        "_target_": "tests.conftest.Optimizer",
        "_partial_": True,
        "_id_": "opt",
        "lr": 0.001,
      },
      "trainer": {
        "_target_": "tests.conftest.Trainer",
        "model": {
          "_target_": "tests.conftest.Model",
          "encoder": {"_target_": "tests.conftest.Encoder"},
        },
        "optimizer": {"_ref_": "opt"},
      },
    }

    result = dict_to_config(data, ctx=ctx)
    resolve_placeholders(result, ctx.registry)

    assert isinstance(result["opt1"], fdl.Partial)
    assert result["trainer"].optimizer is result["opt1"]

  def test_partial_serialization_with_dag(self) -> None:
    """Serialize and restore partial with DAG structure."""
    shared_opt = fdl.Partial(Optimizer, lr=0.01)
    t1 = fdl.Config(
      Trainer,
      model=fdl.Config(Model, encoder=fdl.Config(Encoder)),
      optimizer=shared_opt,
    )
    t2 = fdl.Config(
      Trainer,
      model=fdl.Config(Model, encoder=fdl.Config(Encoder)),
      optimizer=shared_opt,
    )
    data = {"t1": t1, "t2": t2}

    as_dict = config_to_dict(data)

    # Verify partial flag preserved
    opt1 = as_dict["t1"]["optimizer"]
    opt2 = as_dict["t2"]["optimizer"]
    has_partial = opt1.get("_partial_") is True or opt2.get("_partial_") is True
    has_ref = "_ref_" in opt1 or "_ref_" in opt2
    assert has_partial and has_ref

    # Restore
    ctx = ParserContext()
    restored = dict_to_config(as_dict, ctx=ctx)
    resolve_placeholders(restored, ctx.registry)

    assert isinstance(restored["t1"].optimizer, fdl.Partial)
    assert restored["t1"].optimizer is restored["t2"].optimizer


class TestCallFalseWithReferences:
  """Tests for _call_: false combined with _id_/_ref_."""

  def test_call_false_with_shared_reference(self) -> None:
    """Class reference shared via _id_/_ref_."""
    ctx = ParserContext()
    data = {
      "shared_cls": {
        "_target_": "tests.conftest.Encoder",
        "_call_": False,
        "_id_": "enc_cls",
      },
      "factory1": {"_target_": "tests.conftest.Factory", "cls": {"_ref_": "enc_cls"}},
      "factory2": {"_target_": "tests.conftest.Factory", "cls": {"_ref_": "enc_cls"}},
    }

    result = dict_to_config(data, ctx=ctx)
    resolve_placeholders(result, ctx.registry)

    assert result["shared_cls"] is Encoder
    assert result["factory1"].cls is Encoder
    assert result["factory2"].cls is Encoder

  def test_call_false_serialization_with_dag(self) -> None:
    """Serialize class references with DAG structure."""
    f1 = fdl.Config(Factory, cls=Model)
    f2 = fdl.Config(Factory, cls=Model)
    data = {"f1": f1, "f2": f2}

    as_dict = config_to_dict(data)

    # Both should have _call_: false, one has _id_, other has _ref_
    cls1 = as_dict["f1"]["cls"]
    cls2 = as_dict["f2"]["cls"]
    assert cls1.get("_call_") is False or "_ref_" in cls1
    assert cls2.get("_call_") is False or "_ref_" in cls2

    # Restore
    ctx = ParserContext()
    restored = dict_to_config(as_dict, ctx=ctx)
    resolve_placeholders(restored, ctx.registry)

    assert restored["f1"].cls is Model
    assert restored["f2"].cls is Model


class TestArgsWithReferences:
  """Tests for _args_ combined with _id_/_ref_."""

  def test_args_with_referenced_object(self) -> None:
    """Positional argument that is a reference."""
    ctx = ParserContext()
    data = {
      "encoder": {
        "_target_": "tests.conftest.Encoder",
        "_id_": "enc",
        "vocab_size": 5000,
      },
      "pipeline": {
        "_target_": "tests.conftest.Pipeline",
        "_args_": [{"_ref_": "enc"}],
        "name": "main",
      },
    }

    result = dict_to_config(data, ctx=ctx)
    resolve_placeholders(result, ctx.registry)

    args = getattr(result["pipeline"], "__arguments__", [])
    assert args[0] is result["encoder"]

  def test_args_serialization_with_dag(self) -> None:
    """Serialize positional args with shared reference."""
    shared = fdl.Config(Encoder, vocab_size=1000)
    p1 = fdl.Config(Pipeline, shared, name="p1")
    p2 = fdl.Config(Pipeline, shared, name="p2")
    data = {"p1": p1, "p2": p2, "shared": shared}

    as_dict = config_to_dict(data)

    # Check _args_ contains either full config or _ref_
    args1 = as_dict["p1"]["_args_"]
    args2 = as_dict["p2"]["_args_"]
    assert len(args1) == 1 and len(args2) == 1

    # Restore
    ctx = ParserContext()
    restored = dict_to_config(as_dict, ctx=ctx)
    resolve_placeholders(restored, ctx.registry)

    args_p1 = getattr(restored["p1"], "__arguments__", [])
    args_p2 = getattr(restored["p2"], "__arguments__", [])
    assert args_p1[0] is args_p2[0]  # Same shared object


class TestAllFeaturesCombined:
  """Tests combining all features: _partial_, _call_, _ref_, _args_."""

  def test_all_features_in_one_config(self) -> None:
    """Complex config using all special keys."""
    ctx = ParserContext()
    data = {
      # Shared encoder (regular config with _id_)
      "shared_encoder": {
        "_target_": "tests.conftest.Encoder",
        "_id_": "enc",
        "vocab_size": 50000,
      },
      # Partial optimizer with _id_
      "partial_optimizer": {
        "_target_": "tests.conftest.Optimizer",
        "_partial_": True,
        "_id_": "opt",
        "lr": 0.001,
      },
      # Class reference with _id_
      "model_class": {
        "_target_": "tests.conftest.Model",
        "_call_": False,
        "_id_": "model_cls",
      },
      # Factory using class reference via _ref_
      "factory": {"_target_": "tests.conftest.Factory", "cls": {"_ref_": "model_cls"}},
      # Pipeline using _args_ with _ref_
      "pipeline": {
        "_target_": "tests.conftest.Pipeline",
        "_args_": [{"_ref_": "enc"}],
        "name": "main",
      },
      # Trainer using multiple refs
      "trainer": {
        "_target_": "tests.conftest.Trainer",
        "model": {"_target_": "tests.conftest.Model", "encoder": {"_ref_": "enc"}},
        "optimizer": {"_ref_": "opt"},
      },
    }

    result = dict_to_config(data, ctx=ctx)
    resolve_placeholders(result, ctx.registry)

    # Verify all features work
    assert result["shared_encoder"].vocab_size == 50000
    assert isinstance(result["partial_optimizer"], fdl.Partial)
    assert result["model_class"] is Model
    assert result["factory"].cls is Model
    assert (
      getattr(result["pipeline"], "__arguments__", [])[0] is result["shared_encoder"]
    )
    assert result["trainer"].model.encoder is result["shared_encoder"]
    assert result["trainer"].optimizer is result["partial_optimizer"]

  def test_all_features_roundtrip(self) -> None:
    """Round-trip with all features."""
    # Build complex config
    shared_enc = fdl.Config(Encoder, vocab_size=10000)
    partial_opt = fdl.Partial(Optimizer, lr=0.01)
    factory = fdl.Config(Factory, cls=Decoder)
    pipeline = fdl.Config(Pipeline, shared_enc, name="test")
    model = fdl.Config(
      Model, encoder=shared_enc, decoder=fdl.Partial(Decoder, vocab_size=10000)
    )
    trainer = fdl.Config(Trainer, model=model, optimizer=partial_opt)

    data = {
      "shared_enc": shared_enc,
      "partial_opt": partial_opt,
      "factory": factory,
      "pipeline": pipeline,
      "trainer": trainer,
    }

    # Serialize
    as_dict = config_to_dict(data)

    # Verify special keys
    assert as_dict["factory"]["cls"]["_call_"] is False
    assert as_dict["partial_opt"]["_partial_"] is True
    assert "_args_" in as_dict["pipeline"]
    assert as_dict["trainer"]["model"]["decoder"]["_partial_"] is True

    # Restore
    ctx = ParserContext()
    restored = dict_to_config(as_dict, ctx=ctx)
    resolve_placeholders(restored, ctx.registry)

    # Verify structure
    assert restored["factory"].cls is Decoder
    assert isinstance(restored["partial_opt"], fdl.Partial)
    assert isinstance(restored["trainer"].model.decoder, fdl.Partial)

  def test_complex_yaml_roundtrip(self, fixtures_dir: Path, tmp_path: Path) -> None:
    """Load complex.yaml, serialize, and restore."""
    ctx = ParserContext()
    original = load_yaml(str(fixtures_dir / "complex.yaml"), ctx)
    resolve_placeholders(original, ctx.registry)

    # Verify original structure
    assert original["trainer"].optimizer is original["shared_optimizer"]
    assert original["factory"].cls is Model
    assert isinstance(original["trainer"].model.decoder, fdl.Partial)

    # Serialize to YAML
    output = tmp_path / "complex_output.yaml"
    dump_yaml(original, str(output))

    # Restore
    ctx2 = ParserContext()
    restored = load_yaml(str(output), ctx2)
    resolve_placeholders(restored, ctx2.registry)

    # Verify restored structure
    assert restored["trainer"].optimizer is restored["shared_optimizer"]
    assert restored["factory"].cls is Model


class TestIncludeDefaultsComplex:
  """Tests for include_defaults with complex structures."""

  def test_include_defaults_with_partial(self) -> None:
    """Include defaults for partial configs."""
    partial = fdl.Partial(Optimizer)  # Uses all defaults
    as_dict = config_to_dict(partial, include_defaults=True)

    assert as_dict["_partial_"] is True
    assert as_dict["lr"] == 0.001
    assert as_dict["weight_decay"] == 0.0

  def test_include_defaults_with_call_false(self) -> None:
    """Include defaults for class references in factory."""
    factory = fdl.Config(Factory)  # cls defaults to Encoder
    as_dict = config_to_dict(factory, include_defaults=True)

    # cls should be expanded with _call_: false and Encoder's defaults
    assert as_dict["cls"]["_call_"] is False
    assert as_dict["cls"]["_target_"] == "tests.conftest.Encoder"
    assert as_dict["cls"]["vocab_size"] == 32000
    assert as_dict["cls"]["hidden_dim"] == 256

  def test_include_defaults_with_dag(self) -> None:
    """Include defaults preserves DAG structure."""
    shared = fdl.Config(Encoder, vocab_size=5000)
    m1 = fdl.Config(Model, encoder=shared)
    m2 = fdl.Config(Model, encoder=shared)
    data = {"m1": m1, "m2": m2}

    as_dict = config_to_dict(data, include_defaults=True)

    # Should have defaults filled in
    assert as_dict["m1"]["dropout"] == 0.1
    assert as_dict["m2"]["dropout"] == 0.1

    # DAG should still work
    ctx = ParserContext()
    restored = dict_to_config(as_dict, ctx=ctx)
    resolve_placeholders(restored, ctx.registry)
    assert restored["m1"].encoder is restored["m2"].encoder

  def test_include_defaults_complex_tree(self) -> None:
    """Include defaults with deep nesting."""
    trainer = fdl.Config(
      Trainer,
      model=fdl.Config(Model, encoder=fdl.Config(Encoder, vocab_size=1000)),
      optimizer=fdl.Config(Optimizer),
    )

    as_dict = config_to_dict(trainer, include_defaults=True)

    # Check nested defaults
    assert as_dict["max_epochs"] == 10
    assert as_dict["model"]["dropout"] == 0.1
    assert as_dict["model"]["encoder"]["hidden_dim"] == 256
    assert as_dict["model"]["encoder"]["num_layers"] == 4
    assert as_dict["optimizer"]["lr"] == 0.001
    assert as_dict["optimizer"]["weight_decay"] == 0.0


class TestNemoBackendComplex:
  """Tests for complex scenarios with NeMo backend."""

  def test_nemo_all_features(self) -> None:
    """NeMo backend with all features."""
    ctx = ParserContext(backend=Backend.NEMO)
    data = {
      "encoder": {"_target_": "tests.conftest.Encoder", "_id_": "enc"},
      "partial_opt": {
        "_target_": "tests.conftest.Optimizer",
        "_partial_": True,
        "lr": 0.01,
      },
      "factory": {
        "_target_": "tests.conftest.Factory",
        "cls": {"_target_": "tests.conftest.Model", "_call_": False},
      },
      "model": {"_target_": "tests.conftest.Model", "encoder": {"_ref_": "enc"}},
    }

    result = dict_to_config(data, ctx=ctx)
    resolve_placeholders(result, ctx.registry)

    assert isinstance(result["encoder"], run.Config)
    assert isinstance(result["partial_opt"], run.Partial)
    assert result["factory"].cls is Model
    assert result["model"].encoder is result["encoder"]

  def test_nemo_roundtrip_complex(self) -> None:
    """NeMo round-trip with complex config."""
    encoder = run.Config(Encoder, vocab_size=5000)
    partial = run.Partial(Optimizer, lr=0.01)
    factory = run.Config(Factory, cls=Model)
    data = {"encoder": encoder, "partial": partial, "factory": factory}

    as_dict = config_to_dict(data)
    ctx = ParserContext(backend=Backend.NEMO)
    restored = dict_to_config(as_dict, ctx=ctx)

    assert isinstance(restored["encoder"], run.Config)
    assert isinstance(restored["partial"], run.Partial)
    assert restored["factory"].cls is Model
