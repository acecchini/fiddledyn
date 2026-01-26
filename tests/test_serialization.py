"""Tests for serialization: ConfigSerializer, config_to_dict, include_defaults."""

import nemo_run as run

from fiddledyn import config_to_dict
from fiddledyn.serialization import ConfigSerializer

from .conftest import (
  Decoder,
  Encoder,
  Factory,
  MixedArgs,
  Model,
  NestedClass,
  Optimizer,
  Pipeline,
  PositionalArgs,
  SimpleClass,
  Trainer,
)


class TestBasicSerialization:
  """Tests for basic Config to dictionary conversion."""

  def test_serialize_simple_config(self) -> None:
    config = run.Config(SimpleClass, x=42, y="test")
    result = config_to_dict(config)
    assert result["_target_"] == "tests.conftest.SimpleClass"
    assert result["x"] == 42
    assert result["y"] == "test"

  def test_serialize_nested_config(self) -> None:
    child = run.Config(SimpleClass, x=1)
    parent = run.Config(NestedClass, child=child, name="parent")
    result = config_to_dict(parent)
    assert result["child"]["_target_"] == "tests.conftest.SimpleClass"
    assert result["child"]["x"] == 1

  def test_serialize_list_of_configs(self) -> None:
    configs = [run.Config(SimpleClass, x=1), run.Config(SimpleClass, x=2)]
    result = config_to_dict(configs)
    assert len(result) == 2
    assert result[0]["x"] == 1
    assert result[1]["x"] == 2

  def test_serialize_primitives_unchanged(self) -> None:
    assert config_to_dict(42) == 42
    assert config_to_dict("hello") == "hello"
    assert config_to_dict([1, 2, 3]) == [1, 2, 3]


class TestPartialSerialization:
  """Tests for serializing Partial configs."""

  def test_partial_includes_flag(self) -> None:
    partial = run.Partial(Optimizer, lr=0.01)
    result = config_to_dict(partial)
    assert result["_partial_"] is True
    assert result["lr"] == 0.01

  def test_config_no_partial_flag(self) -> None:
    config = run.Config(Optimizer, lr=0.01)
    result = config_to_dict(config)
    assert "_partial_" not in result

  def test_nested_partial(self) -> None:
    partial_dec = run.Partial(Decoder, vocab_size=1000)
    model = run.Config(Model, encoder=run.Config(Encoder), decoder=partial_dec)
    result = config_to_dict(model)
    assert result["decoder"]["_partial_"] is True
    assert "_partial_" not in result["encoder"]


class TestCallFalseSerialization:
  """Tests for serializing raw class references."""

  def test_raw_class_serializes_with_call_false(self) -> None:
    config = run.Config(Factory, cls=Encoder)
    result = config_to_dict(config)
    assert result["cls"]["_target_"] == "tests.conftest.Encoder"
    assert result["cls"]["_call_"] is False

  def test_multiple_raw_classes(self) -> None:
    config = run.Config(Factory, cls=Decoder)
    result = config_to_dict(config)
    assert result["cls"]["_call_"] is False

  def test_raw_class_in_args(self) -> None:
    config = run.Config(Pipeline, Encoder)
    result = config_to_dict(config)
    assert result["_args_"][0]["_call_"] is False


class TestArgsSerialization:
  """Tests for serializing positional arguments."""

  def test_positional_args_in_args_key(self) -> None:
    config = run.Config(PositionalArgs, 10, 20, c=30)
    result = config_to_dict(config)
    assert result["_args_"] == [10, 20]
    assert result["c"] == 30

  def test_nested_config_in_args(self) -> None:
    encoder = run.Config(Encoder, vocab_size=5000)
    config = run.Config(Pipeline, encoder, name="test")
    result = config_to_dict(config)
    assert result["_args_"][0]["_target_"] == "tests.conftest.Encoder"
    assert result["_args_"][0]["vocab_size"] == 5000

  def test_mixed_args(self) -> None:
    config = run.Config(MixedArgs, 42, regular="custom", kw_only=2.5)
    result = config_to_dict(config)
    assert result["_args_"] == [42]
    assert result["regular"] == "custom"
    assert result["kw_only"] == 2.5


class TestDAGSerialization:
  """Tests for serializing DAG structures with shared references."""

  def test_shared_config_uses_id_and_ref(self) -> None:
    shared = run.Config(Encoder, vocab_size=1000)
    m1 = run.Config(Model, encoder=shared)
    m2 = run.Config(Model, encoder=shared)
    data = {"m1": m1, "m2": m2}

    result = config_to_dict(data)

    # One should have _id_, the other _ref_
    m1_enc = result["m1"]["encoder"]
    m2_enc = result["m2"]["encoder"]

    has_id = "_id_" in m1_enc or "_id_" in m2_enc
    has_ref = "_ref_" in m1_enc or "_ref_" in m2_enc

    assert has_id and has_ref

  def test_single_use_config_no_id(self) -> None:
    encoder = run.Config(Encoder)
    model = run.Config(Model, encoder=encoder)
    result = config_to_dict(model)
    assert "_id_" not in result["encoder"]


class TestIncludeDefaults:
  """Tests for include_defaults=True."""

  def test_include_scalar_defaults(self) -> None:
    config = run.Config(SimpleClass, x=42)  # y defaults to "default"
    result = config_to_dict(config, include_defaults=True)
    assert result["x"] == 42
    assert result["y"] == "default"

  def test_without_include_defaults(self) -> None:
    config = run.Config(SimpleClass, x=42)
    result = config_to_dict(config, include_defaults=False)
    assert result["x"] == 42
    assert "y" not in result

  def test_include_nested_defaults(self) -> None:
    encoder = run.Config(Encoder, vocab_size=50000)  # hidden_dim defaults to 256
    model = run.Config(Model, encoder=encoder)  # dropout defaults to 0.1

    result = config_to_dict(model, include_defaults=True)

    assert result["dropout"] == 0.1
    assert result["encoder"]["hidden_dim"] == 256
    assert result["encoder"]["num_layers"] == 4

  def test_include_defaults_with_callable(self) -> None:
    # Factory has cls=Encoder as default
    config = run.Config(Factory)
    result = config_to_dict(config, include_defaults=True)

    assert "cls" in result
    assert result["cls"]["_call_"] is False
    assert result["cls"]["_target_"] == "tests.conftest.Encoder"

  def test_callable_default_includes_its_defaults(self) -> None:
    config = run.Config(Factory)
    result = config_to_dict(config, include_defaults=True)

    # Encoder's defaults should be included
    assert result["cls"]["vocab_size"] == 32000
    assert result["cls"]["hidden_dim"] == 256


class TestConfigSerializer:
  """Tests for ConfigSerializer class."""

  def test_serializer_default_no_include_defaults(self) -> None:
    serializer = ConfigSerializer()
    assert serializer.include_defaults is False

  def test_serializer_with_include_defaults(self) -> None:
    serializer = ConfigSerializer(include_defaults=True)
    assert serializer.include_defaults is True

  def test_serialize_method(self) -> None:
    serializer = ConfigSerializer()
    config = run.Config(SimpleClass, x=1)
    result = serializer.serialize(config)
    assert result["x"] == 1

  def test_to_yaml_returns_string(self) -> None:
    serializer = ConfigSerializer()
    config = run.Config(SimpleClass, x=42, y="test")
    yaml_str = serializer.to_yaml(config)
    assert isinstance(yaml_str, str)
    assert "_target_:" in yaml_str
    assert "x: 42" in yaml_str

  def test_to_yaml_writes_file(self, tmp_path) -> None:
    serializer = ConfigSerializer()
    config = run.Config(SimpleClass, x=42)
    path = tmp_path / "test.yaml"

    result = serializer.to_yaml(config, str(path))

    assert result is None
    assert path.exists()
    content = path.read_text()
    assert "x: 42" in content


class TestEdgeCases:
  """Edge case tests for serialization."""

  def test_empty_config_args(self) -> None:
    # Config with no explicit arguments
    config = run.Config(Encoder)
    result = config_to_dict(config)
    assert result["_target_"] == "tests.conftest.Encoder"
    # No arguments should be in output (no include_defaults)
    assert "vocab_size" not in result

  def test_none_value_preserved(self) -> None:
    encoder = run.Config(Encoder)
    model = run.Config(Model, encoder=encoder, decoder=None)
    result = config_to_dict(model)
    assert result["decoder"] is None

  def test_list_value(self) -> None:
    data = {"configs": [run.Config(SimpleClass, x=1), run.Config(SimpleClass, x=2)]}
    result = config_to_dict(data)
    assert len(result["configs"]) == 2

  def test_deeply_nested(self) -> None:
    encoder = run.Config(Encoder, vocab_size=10000)
    model = run.Config(Model, encoder=encoder)
    optimizer = run.Config(Optimizer, lr=0.001)
    trainer = run.Config(Trainer, model=model, optimizer=optimizer)

    result = config_to_dict(trainer)

    assert result["model"]["encoder"]["vocab_size"] == 10000
    assert result["optimizer"]["lr"] == 0.001
