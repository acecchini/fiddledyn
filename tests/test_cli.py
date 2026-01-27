"""Tests for CLI: parse_cli and _set_nested_value."""

import sys
from pathlib import Path
from typing import Any
from unittest.mock import patch

import fiddle as fdl
import nemo_run as run
import pytest

from fiddledyn.cli import _set_nested_value, parse_cli

from .conftest import SimpleClass


class TestSetNestedValue:
  """Tests for _set_nested_value helper function."""

  def test_set_in_dict(self) -> None:
    data: dict[str, Any] = {"a": {"b": 1}}
    _set_nested_value(data, "a.b", 99)
    assert data["a"]["b"] == 99

  def test_set_creates_intermediate_dicts(self) -> None:
    data: dict[str, Any] = {}
    _set_nested_value(data, "a.b.c", "value")
    assert data["a"]["b"]["c"] == "value"

  def test_set_in_list(self) -> None:
    data: list[Any] = [{"x": 1}, {"x": 2}]
    _set_nested_value(data, "0.x", 100)
    assert data[0]["x"] == 100

  def test_set_extends_list(self) -> None:
    data: list[Any] = []
    _set_nested_value(data, "2", "value")
    assert len(data) == 3
    assert data[2] == "value"

  def test_set_in_fiddle_config(self) -> None:
    config = fdl.Config(SimpleClass, x=1)
    _set_nested_value(config, "x", 42)
    assert config.x == 42

  def test_set_in_nemo_config(self) -> None:
    config = run.Config(SimpleClass, x=1)
    _set_nested_value(config, "x", 42)
    assert config.x == 42


class TestParseCli:
  """Tests for parse_cli function (default Fiddle backend)."""

  def test_factory_flag_short(self, fixtures_dir: Path) -> None:
    path = str(fixtures_dir / "basic.yaml")
    with patch.object(sys, "argv", ["prog", "-f", path]):
      result = parse_cli()

    assert isinstance(result, fdl.Config)
    assert result.__fn_or_cls__ == SimpleClass
    assert result.x == 42

  def test_factory_flag_long(self, fixtures_dir: Path) -> None:
    path = str(fixtures_dir / "basic.yaml")
    with patch.object(sys, "argv", ["prog", f"--factory={path}"]):
      result = parse_cli()

    assert isinstance(result, fdl.Config)
    assert result.x == 42

  def test_scalar_override(self, fixtures_dir: Path) -> None:
    path = str(fixtures_dir / "basic.yaml")
    with patch.object(sys, "argv", ["prog", "-f", path, "x=999"]):
      result = parse_cli()

    assert isinstance(result, fdl.Config)
    assert result.x == 999

  def test_nested_override(self, fixtures_dir: Path) -> None:
    path = str(fixtures_dir / "nested.yaml")
    with patch.object(sys, "argv", ["prog", "-f", path, "encoder.vocab_size=123"]):
      result = parse_cli()

    assert isinstance(result, fdl.Config)
    assert result.encoder.vocab_size == 123

  def test_as_dict_returns_dict(self, fixtures_dir: Path) -> None:
    path = str(fixtures_dir / "basic.yaml")
    with patch.object(sys, "argv", ["prog", "-f", path]):
      result = parse_cli(as_dict=True)

    assert isinstance(result, dict)
    assert result["_target_"] == "tests.conftest.SimpleClass"
    assert result["x"] == 42

  def test_nemo_backend(self, fixtures_dir: Path) -> None:
    path = str(fixtures_dir / "basic.yaml")
    with patch.object(sys, "argv", ["prog", "-f", path]):
      result = parse_cli(backend="nemo")

    assert isinstance(result, run.Config)

  def test_missing_factory_filename_raises(self) -> None:
    with patch.object(sys, "argv", ["prog", "-f"]):
      with pytest.raises(ValueError, match="-f requires filename"):
        parse_cli()

  def test_no_args_returns_empty_dict(self) -> None:
    with patch.object(sys, "argv", ["prog"]):
      result = parse_cli()

    assert result == {}


class TestCliFileOverride:
  """Tests for file-based overrides (@file.yaml syntax)."""

  def test_file_override_config(self, fixtures_dir: Path, tmp_path: Path) -> None:
    # Create override file with a Config structure
    override_file = tmp_path / "encoder.yaml"
    override_file.write_text("""
_target_: tests.conftest.Encoder
vocab_size: 999
hidden_dim: 128
""")

    base_path = str(fixtures_dir / "nested.yaml")
    with patch.object(
      sys, "argv", ["prog", "-f", base_path, f"encoder=@{override_file}"]
    ):
      result = parse_cli()

    # encoder should be replaced with the loaded Config
    assert isinstance(result, fdl.Config)
    assert result.encoder.vocab_size == 999
    assert result.encoder.hidden_dim == 128

  def test_file_override_scalar(self, fixtures_dir: Path, tmp_path: Path) -> None:
    # Create override file with just a scalar
    override_file = tmp_path / "scalar.yaml"
    override_file.write_text("new_value")

    base_path = str(fixtures_dir / "basic.yaml")
    with patch.object(sys, "argv", ["prog", "-f", base_path, f"y=@{override_file}"]):
      result = parse_cli()

    assert isinstance(result, fdl.Config)
    assert result.y == "new_value"

  def test_file_override_as_dict(self, fixtures_dir: Path, tmp_path: Path) -> None:
    override_file = tmp_path / "enc.yaml"
    override_file.write_text("""
_target_: tests.conftest.Encoder
vocab_size: 999
""")

    base_path = str(fixtures_dir / "nested.yaml")
    with patch.object(
      sys, "argv", ["prog", "-f", base_path, f"encoder=@{override_file}"]
    ):
      result = parse_cli(as_dict=True)

    assert result["encoder"]["vocab_size"] == 999
