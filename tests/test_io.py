"""Tests for file I/O: load_yaml, dump_yaml."""

from pathlib import Path

import nemo_run as run

from fiddledyn import Backend, ParserContext, dump_yaml, load_yaml, resolve_placeholders

from .conftest import Encoder, Model, Optimizer, SimpleClass


class TestLoadYaml:
  """Tests for load_yaml function."""

  def test_load_basic(self, fixtures_dir: Path, nemo_ctx: ParserContext) -> None:
    result = load_yaml(str(fixtures_dir / "basic.yaml"), nemo_ctx)
    assert result.__fn_or_cls__ == SimpleClass
    assert result.x == 42
    assert result.y == "test"

  def test_load_nested(self, fixtures_dir: Path, nemo_ctx: ParserContext) -> None:
    result = load_yaml(str(fixtures_dir / "nested.yaml"), nemo_ctx)
    assert result.__fn_or_cls__ == Model
    assert result.encoder.vocab_size == 50000
    assert result.dropout == 0.2

  def test_load_partial(self, fixtures_dir: Path, nemo_ctx: ParserContext) -> None:
    result = load_yaml(str(fixtures_dir / "partial.yaml"), nemo_ctx)
    assert isinstance(result, run.Partial)
    assert result.lr == 0.001

  def test_load_dag(self, fixtures_dir: Path, nemo_ctx: ParserContext) -> None:
    result = load_yaml(str(fixtures_dir / "dag.yaml"), nemo_ctx)
    resolve_placeholders(result, nemo_ctx.registry)

    # Both models should share the same encoder
    assert result["model1"].encoder is result["model2"].encoder
    assert result["model1"].encoder is result["shared_encoder"]

  def test_load_as_dict(self, fixtures_dir: Path, nemo_ctx: ParserContext) -> None:
    result = load_yaml(str(fixtures_dir / "basic.yaml"), nemo_ctx, as_dict=True)
    assert isinstance(result, dict)
    assert result["_target_"] == "tests.conftest.SimpleClass"
    assert result["x"] == 42

  def test_load_with_fiddle_backend(self, fixtures_dir: Path) -> None:
    import fiddle as fdl

    ctx = ParserContext(backend=Backend.FIDDLE)
    result = load_yaml(str(fixtures_dir / "basic.yaml"), ctx)
    assert isinstance(result, fdl.Config)

  def test_load_creates_context_if_none(self, fixtures_dir: Path) -> None:
    result = load_yaml(str(fixtures_dir / "basic.yaml"))
    assert isinstance(result, run.Config)


class TestDumpYaml:
  """Tests for dump_yaml function."""

  def test_dump_to_string(self) -> None:
    config = run.Config(SimpleClass, x=42, y="test")
    yaml_str = dump_yaml(config)

    assert isinstance(yaml_str, str)
    assert "_target_: tests.conftest.SimpleClass" in yaml_str
    assert "x: 42" in yaml_str
    assert "y: test" in yaml_str

  def test_dump_to_file(self, tmp_path: Path) -> None:
    config = run.Config(SimpleClass, x=42)
    path = tmp_path / "output.yaml"

    result = dump_yaml(config, str(path))

    assert result is None
    assert path.exists()
    content = path.read_text()
    assert "x: 42" in content

  def test_dump_with_include_defaults(self) -> None:
    config = run.Config(SimpleClass, x=42)
    yaml_str = dump_yaml(config, include_defaults=True)

    assert yaml_str is not None
    assert "y: default" in yaml_str

  def test_dump_partial(self) -> None:
    partial = run.Partial(Optimizer, lr=0.01)
    yaml_str = dump_yaml(partial)

    assert yaml_str is not None
    assert "_partial_: true" in yaml_str

  def test_dump_nested(self) -> None:
    encoder = run.Config(Encoder, vocab_size=1000)
    model = run.Config(Model, encoder=encoder)
    yaml_str = dump_yaml(model)

    assert yaml_str is not None
    assert "encoder:" in yaml_str
    assert "vocab_size: 1000" in yaml_str


class TestLoadDumpRoundTrip:
  """Tests for load_yaml -> dump_yaml round trip."""

  def test_roundtrip_basic(
    self, fixtures_dir: Path, tmp_path: Path, nemo_ctx: ParserContext
  ) -> None:
    # Load
    original = load_yaml(str(fixtures_dir / "basic.yaml"), nemo_ctx)

    # Dump
    output_path = tmp_path / "output.yaml"
    dump_yaml(original, str(output_path))

    # Reload
    ctx2 = ParserContext()
    restored = load_yaml(str(output_path), ctx2)

    assert restored.x == original.x
    assert restored.y == original.y

  def test_roundtrip_nested(
    self, fixtures_dir: Path, tmp_path: Path, nemo_ctx: ParserContext
  ) -> None:
    original = load_yaml(str(fixtures_dir / "nested.yaml"), nemo_ctx)

    output_path = tmp_path / "output.yaml"
    dump_yaml(original, str(output_path))

    ctx2 = ParserContext()
    restored = load_yaml(str(output_path), ctx2)

    assert restored.encoder.vocab_size == original.encoder.vocab_size
    assert restored.dropout == original.dropout

  def test_roundtrip_partial(
    self, fixtures_dir: Path, tmp_path: Path, nemo_ctx: ParserContext
  ) -> None:
    original = load_yaml(str(fixtures_dir / "partial.yaml"), nemo_ctx)
    assert isinstance(original, run.Partial)

    output_path = tmp_path / "output.yaml"
    dump_yaml(original, str(output_path))

    ctx2 = ParserContext()
    restored = load_yaml(str(output_path), ctx2)

    assert isinstance(restored, run.Partial)
    assert restored.lr == original.lr
