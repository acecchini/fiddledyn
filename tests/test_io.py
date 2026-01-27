"""Tests for file I/O: load_yaml, dump_yaml."""

from pathlib import Path

import fiddle as fdl
import nemo_run as run

from fiddledyn import Backend, ParserContext, dump_yaml, load_yaml, resolve_placeholders

from .conftest import Encoder, Model, Optimizer, SimpleClass


class TestLoadYaml:
  """Tests for load_yaml function."""

  def test_load_basic(self, fixtures_dir: Path) -> None:
    result = load_yaml(str(fixtures_dir / "basic.yaml"))
    assert result.__fn_or_cls__ == SimpleClass
    assert result.x == 42
    assert result.y == "test"

  def test_load_nested(self, fixtures_dir: Path) -> None:
    result = load_yaml(str(fixtures_dir / "nested.yaml"))
    assert result.__fn_or_cls__ == Model
    assert result.encoder.vocab_size == 50000
    assert result.dropout == 0.2

  def test_load_partial(self, fixtures_dir: Path) -> None:
    result = load_yaml(str(fixtures_dir / "partial.yaml"))
    assert isinstance(result, fdl.Partial)
    assert result.lr == 0.001

  def test_load_dag(self, fixtures_dir: Path) -> None:
    ctx = ParserContext()
    result = load_yaml(str(fixtures_dir / "dag.yaml"), ctx)
    resolve_placeholders(result, ctx.registry)

    # Both models should share the same encoder
    assert result["model1"].encoder is result["model2"].encoder
    assert result["model1"].encoder is result["shared_encoder"]

  def test_load_as_dict(self, fixtures_dir: Path) -> None:
    result = load_yaml(str(fixtures_dir / "basic.yaml"), as_dict=True)
    assert isinstance(result, dict)
    assert result["_target_"] == "tests.conftest.SimpleClass"
    assert result["x"] == 42

  def test_load_with_nemo_backend(self, fixtures_dir: Path) -> None:
    ctx = ParserContext(backend=Backend.NEMO)
    result = load_yaml(str(fixtures_dir / "basic.yaml"), ctx)
    assert isinstance(result, run.Config)

  def test_load_creates_context_if_none(self, fixtures_dir: Path) -> None:
    result = load_yaml(str(fixtures_dir / "basic.yaml"))
    # Default is Fiddle backend
    assert isinstance(result, fdl.Config)


class TestDumpYaml:
  """Tests for dump_yaml function."""

  def test_dump_to_string(self) -> None:
    config = fdl.Config(SimpleClass, x=42, y="test")
    yaml_str = dump_yaml(config)

    assert isinstance(yaml_str, str)
    assert "_target_: tests.conftest.SimpleClass" in yaml_str
    assert "x: 42" in yaml_str
    assert "y: test" in yaml_str

  def test_dump_to_file(self, tmp_path: Path) -> None:
    config = fdl.Config(SimpleClass, x=42)
    path = tmp_path / "output.yaml"

    result = dump_yaml(config, str(path))

    assert result is None
    assert path.exists()
    content = path.read_text()
    assert "x: 42" in content

  def test_dump_with_include_defaults(self) -> None:
    config = fdl.Config(SimpleClass, x=42)
    yaml_str = dump_yaml(config, include_defaults=True)

    assert yaml_str is not None
    assert "y: default" in yaml_str

  def test_dump_partial(self) -> None:
    partial = fdl.Partial(Optimizer, lr=0.01)
    yaml_str = dump_yaml(partial)

    assert yaml_str is not None
    assert "_partial_: true" in yaml_str

  def test_dump_nested(self) -> None:
    encoder = fdl.Config(Encoder, vocab_size=1000)
    model = fdl.Config(Model, encoder=encoder)
    yaml_str = dump_yaml(model)

    assert yaml_str is not None
    assert "encoder:" in yaml_str
    assert "vocab_size: 1000" in yaml_str


class TestLoadDumpRoundTrip:
  """Tests for load_yaml -> dump_yaml round trip."""

  def test_roundtrip_basic(self, fixtures_dir: Path, tmp_path: Path) -> None:
    # Load
    original = load_yaml(str(fixtures_dir / "basic.yaml"))

    # Dump
    output_path = tmp_path / "output.yaml"
    dump_yaml(original, str(output_path))

    # Reload
    restored = load_yaml(str(output_path))

    assert restored.x == original.x
    assert restored.y == original.y

  def test_roundtrip_nested(self, fixtures_dir: Path, tmp_path: Path) -> None:
    original = load_yaml(str(fixtures_dir / "nested.yaml"))

    output_path = tmp_path / "output.yaml"
    dump_yaml(original, str(output_path))

    restored = load_yaml(str(output_path))

    assert restored.encoder.vocab_size == original.encoder.vocab_size
    assert restored.dropout == original.dropout

  def test_roundtrip_partial(self, fixtures_dir: Path, tmp_path: Path) -> None:
    original = load_yaml(str(fixtures_dir / "partial.yaml"))
    assert isinstance(original, fdl.Partial)

    output_path = tmp_path / "output.yaml"
    dump_yaml(original, str(output_path))

    restored = load_yaml(str(output_path))

    assert isinstance(restored, fdl.Partial)
    assert restored.lr == original.lr
