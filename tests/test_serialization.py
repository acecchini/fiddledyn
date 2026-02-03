"""Tests for serialization: ConfigSerializer, config_to_dict, include_defaults."""

from math import sqrt

import nemo_run as run
import pytest

from fiddledyn import config_to_dict
from fiddledyn.serialization import ConfigSerializer
from fiddledyn.utils import is_jsonable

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


class TestCallableSerializationAllTypes:
  """Tests for serializing all types of callables."""

  def test_builtin_function_serializes(self) -> None:
    """Built-in functions like math.sqrt should be serialized."""

    class ModelWithFn:
      def __init__(self, fn=sqrt):
        self.fn = fn

    config = run.Config(ModelWithFn, fn=sqrt)
    result = config_to_dict(config)

    assert result["fn"]["_target_"] == "math.sqrt"
    assert result["fn"]["_call_"] is False

  def test_user_function_serializes(self) -> None:
    """User-defined functions should be serialized."""

    def my_activation(x: float) -> float:
      return x * 2

    class ModelWithFn:
      def __init__(self, fn):
        self.fn = fn

    config = run.Config(ModelWithFn, fn=my_activation)
    result = config_to_dict(config)

    assert "_target_" in result["fn"]
    assert "my_activation" in result["fn"]["_target_"]
    assert result["fn"]["_call_"] is False

  def test_method_serializes(self) -> None:
    """Bound methods should be serialized."""

    class Helper:
      def process(self, x):
        return x

    class ModelWithFn:
      def __init__(self, fn):
        self.fn = fn

    helper = Helper()
    config = run.Config(ModelWithFn, fn=helper.process)
    result = config_to_dict(config)

    assert result["fn"]["_call_"] is False
    # Local class methods fall back to __name__ since the qualname
    # path (with <locals>) can't be resolved.
    assert "process" in result["fn"]["_target_"]

  def test_lambda_serializes(self) -> None:
    """Lambda functions should be serialized."""

    class ModelWithFn:
      def __init__(self, fn):
        self.fn = fn

    config = run.Config(ModelWithFn, fn=lambda x: x + 1)
    result = config_to_dict(config)

    assert result["fn"]["_call_"] is False
    assert "<lambda>" in result["fn"]["_target_"]


class TestCExtCallableSerialization:
  """Tests for C-extension-like callables where __qualname__ differs from __name__.

  Simulates the behavior of packages like torch where functions originate
  from internal C++ classes and are re-exported at the module level.
  """

  def test_cext_function_serializes_with_resolvable_path(self) -> None:
    """C-extension-like functions should serialize with a resolvable _target_."""
    from .conftest import mock_cext_module

    class ModelWithFn:
      def __init__(self, fn):
        self.fn = fn

    config = run.Config(ModelWithFn, fn=mock_cext_module.my_func)
    result = config_to_dict(config)

    # Should use __name__ path since __qualname__ includes internal class
    assert result["fn"]["_target_"] == "_mock_cext_pkg.my_func"
    assert result["fn"]["_call_"] is False

  def test_cext_function_roundtrip(self) -> None:
    """C-extension-like functions should round-trip correctly."""
    from .conftest import mock_cext_module

    # Use Factory from conftest (resolvable) with the mock C-ext function
    config = run.Config(Factory, cls=mock_cext_module.my_func)
    as_dict = config_to_dict(config)

    from fiddledyn import dict_to_config

    restored = dict_to_config(as_dict)
    assert restored.cls is mock_cext_module.my_func

  def test_cext_function_qualname_not_used_when_unresolvable(self) -> None:
    """Ensure qualname path (with internal class nesting) is NOT used."""
    from .conftest import mock_cext_module

    fn = mock_cext_module.my_func
    # Verify the qualname has internal class nesting
    assert "." in fn.__qualname__
    assert fn.__qualname__ != fn.__name__

    from fiddledyn.utils import get_target_name

    target = get_target_name(fn)
    # Should NOT include the internal class name
    assert "_InternalOps" not in target
    assert target == "_mock_cext_pkg.my_func"

  def test_regular_nested_class_uses_qualname(self) -> None:
    """For regular Python nested classes, qualname should be preferred."""
    from fiddledyn.utils import get_target_name

    # Encoder is a top-level class in conftest — qualname == name
    target = get_target_name(Encoder)
    assert target == "tests.conftest.Encoder"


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


class TestDeepDefaults:
  """Tests for deep_defaults parameter."""

  def test_deep_defaults_true_expands_callable_defaults(self) -> None:
    """With deep_defaults=True, callable defaults include their own defaults."""
    config = run.Config(Factory)
    result = config_to_dict(config, include_defaults=True, deep_defaults=True)

    # Encoder's defaults should be included
    assert result["cls"]["vocab_size"] == 32000
    assert result["cls"]["hidden_dim"] == 256

  def test_deep_defaults_false_no_expansion(self) -> None:
    """With deep_defaults=False, callable defaults are shallow."""
    config = run.Config(Factory)
    result = config_to_dict(config, include_defaults=True, deep_defaults=False)

    # Only _target_ and _call_ should be present
    assert result["cls"]["_target_"] == "tests.conftest.Encoder"
    assert result["cls"]["_call_"] is False
    assert "vocab_size" not in result["cls"]
    assert "hidden_dim" not in result["cls"]

  def test_deep_defaults_default_is_true(self) -> None:
    """By default, deep_defaults should be True (backward compat)."""
    serializer = ConfigSerializer(include_defaults=True)
    assert serializer.deep_defaults is True

    config = run.Config(Factory)
    result = serializer.serialize(config)

    # Should have deep expansion by default
    assert result["cls"]["vocab_size"] == 32000

  def test_deep_defaults_false_with_nested_callables(self) -> None:
    """deep_defaults=False should not recurse into nested callable defaults."""

    class OuterFactory:
      def __init__(self, inner: type = Factory):
        self.inner = inner

    config = run.Config(OuterFactory)
    result = config_to_dict(config, include_defaults=True, deep_defaults=False)

    # inner should only have _target_ and _call_
    assert result["inner"]["_target_"] == "tests.conftest.Factory"
    assert result["inner"]["_call_"] is False
    assert "cls" not in result["inner"]
    assert "name" not in result["inner"]

  def test_deep_defaults_only_affects_include_defaults(self) -> None:
    """deep_defaults has no effect when include_defaults=False."""
    config = run.Config(Factory, cls=Encoder)  # Explicitly set
    result = config_to_dict(config, include_defaults=False, deep_defaults=True)

    # cls should still be serialized with _call_: false
    assert result["cls"]["_call_"] is False
    # But no defaults from Factory or Encoder
    assert "name" not in result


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


class TestJsonSerializableCheck:
  """Tests for json_serializable mode."""

  def test_json_serializable_converts_np_array(self) -> None:
    np = pytest.importorskip("numpy")

    arr = np.array([1, 2, 3])
    config = run.Config(SimpleClass, x=arr)
    result = config_to_dict(config, json_serializable=True)

    assert is_jsonable(result)
    assert result["x"] == [1.0, 2.0, 3.0]

  def test_json_serializable_converts_torch_tensor(self) -> None:
    torch = pytest.importorskip("torch")

    arr = torch.tensor([1, 2, 3])
    config = run.Config(SimpleClass, x=arr)
    result = config_to_dict(config, json_serializable=True)

    assert is_jsonable(result)
    assert result["x"] == [1.0, 2.0, 3.0]

  def test_json_serializable_converts_none(self) -> None:

    arr = None
    config = run.Config(SimpleClass, x=arr)
    result = config_to_dict(config, json_serializable=True)

    assert is_jsonable(result)
    assert result["x"] == None

  def test_json_serializable_catch_none_serialization(self) -> None:

    arr = SimpleClass(x=1)
    config = run.Config(SimpleClass, x=arr)
    # catch that the serialization raises an error
    with pytest.raises(ValueError):
      _ = config_to_dict(config, json_serializable=True)
