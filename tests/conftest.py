"""Shared fixtures and sample classes for FiddleDyn tests.

This module provides:
- Sample classes for testing configuration parsing/serialization
- Pytest fixtures for common test scenarios
- Mock module simulating C-extension callable behavior (torch-like)
"""

import sys
import types
from pathlib import Path
from typing import Any

import fiddle as fdl
import pytest

from fiddledyn import Backend, ParserContext

# =============================================================================
# Sample Classes - Simple
# =============================================================================


class SimpleClass:
  """Basic class with required and optional parameters."""

  def __init__(self, x: int, y: str = "default") -> None:
    self.x = x
    self.y = y


class NestedClass:
  """Class with a nested configuration parameter."""

  def __init__(self, child: Any, name: str = "parent") -> None:
    self.child = child
    self.name = name


# =============================================================================
# Sample Classes - Positional Arguments
# =============================================================================


class PositionalArgs:
  """Class with positional-only arguments."""

  def __init__(self, a: int, b: int, /, c: int = 0) -> None:
    self.a = a
    self.b = b
    self.c = c


class MixedArgs:
  """Class with positional-only, regular, and keyword-only arguments."""

  def __init__(
    self, pos: int, /, regular: str = "default", *, kw_only: float = 1.0
  ) -> None:
    self.pos = pos
    self.regular = regular
    self.kw_only = kw_only


# =============================================================================
# Sample Classes - ML-Style (Encoder/Decoder/Model pattern)
# =============================================================================


class Encoder:
  """Encoder with vocabulary and embedding settings."""

  def __init__(
    self, vocab_size: int = 32000, hidden_dim: int = 256, num_layers: int = 4
  ) -> None:
    self.vocab_size = vocab_size
    self.hidden_dim = hidden_dim
    self.num_layers = num_layers


class Decoder:
  """Decoder with vocabulary and hidden dimension."""

  def __init__(self, vocab_size: int = 32000, hidden_dim: int = 256) -> None:
    self.vocab_size = vocab_size
    self.hidden_dim = hidden_dim


class Model:
  """Model combining encoder and decoder."""

  def __init__(
    self, encoder: Any, decoder: Any | None = None, dropout: float = 0.1
  ) -> None:
    self.encoder = encoder
    self.decoder = decoder
    self.dropout = dropout


class Optimizer:
  """Optimizer with learning rate and weight decay."""

  def __init__(self, lr: float = 0.001, weight_decay: float = 0.0) -> None:
    self.lr = lr
    self.weight_decay = weight_decay


class Trainer:
  """Trainer combining model and optimizer."""

  def __init__(self, model: Any, optimizer: Any, max_epochs: int = 10) -> None:
    self.model = model
    self.optimizer = optimizer
    self.max_epochs = max_epochs


# =============================================================================
# Sample Classes - Factory Pattern (for _call_: false)
# =============================================================================


class Factory:
  """Factory that takes a class reference as parameter."""

  def __init__(self, cls: type = Encoder, config: dict | None = None) -> None:
    self.cls = cls
    self.config = config


class Pipeline:
  """Pipeline with positional stage config."""

  def __init__(self, stage: Any, /, name: str = "pipeline") -> None:
    self.stage = stage
    self.name = name


# =============================================================================
# Mock Module - Simulating C-Extension Callables (torch-like)
# =============================================================================


def _register_mock_cext_module() -> types.ModuleType:
  """Create a mock module simulating C-extension callable behavior.

  Simulates packages like torch where functions originate from internal
  C++ classes (e.g. ``torch._C._VariableFunctions.abs``) but are
  re-exported at the top level (``torch.abs``). In this scenario:

  - ``__module__`` points to the top-level package
  - ``__qualname__`` retains the internal class nesting
  - ``__name__`` matches the public attribute name

  This causes ``module + qualname`` to produce an unresolvable path,
  while ``module + name`` produces the correct public path.
  """
  mod = types.ModuleType("_mock_cext_pkg")
  mod.__package__ = "_mock_cext_pkg"

  # Simulate an internal ops class whose methods are exposed at module level
  class _InternalOps:
    @staticmethod
    def my_func(x: float) -> float:
      return x * 2

    @staticmethod
    def my_other_func(x: float, y: float = 1.0) -> float:
      return x + y

  # Expose functions at module level (like torch.abs = _C._VariableFunctions.abs)
  mod.my_func = _InternalOps.my_func  # type: ignore[attr-defined]
  mod.my_other_func = _InternalOps.my_other_func  # type: ignore[attr-defined]

  # Override __module__ to point to the top-level package
  # (qualname still retains the internal class nesting)
  mod.my_func.__module__ = "_mock_cext_pkg"  # type: ignore[attr-defined]
  mod.my_other_func.__module__ = "_mock_cext_pkg"  # type: ignore[attr-defined]
  # __qualname__ is "_InternalOps.my_func" / "_InternalOps.my_other_func"
  # __name__ is "my_func" / "my_other_func"

  # Register in sys.modules so resolve_target can find it
  sys.modules["_mock_cext_pkg"] = mod
  return mod


# Register at import time so it's available for all tests
mock_cext_module = _register_mock_cext_module()


# =============================================================================
# Fixtures
# =============================================================================


@pytest.fixture
def fixtures_dir() -> Path:
  """Path to the test fixtures directory."""
  return Path(__file__).parent / "fixtures"


@pytest.fixture
def nemo_ctx() -> ParserContext:
  """Fresh ParserContext with NEMO backend."""
  return ParserContext(backend=Backend.NEMO)


@pytest.fixture
def fiddle_ctx() -> ParserContext:
  """Fresh ParserContext with FIDDLE backend."""
  return ParserContext(backend=Backend.FIDDLE)


@pytest.fixture
def simple_config() -> fdl.Config[SimpleClass]:
  """Simple Fiddle Config for basic tests."""
  return fdl.Config(SimpleClass, x=42, y="test")


@pytest.fixture
def nested_config() -> fdl.Config[NestedClass]:
  """Nested Fiddle Config for hierarchy tests."""
  child = fdl.Config(SimpleClass, x=1, y="child")
  return fdl.Config(NestedClass, child=child, name="parent")


@pytest.fixture
def dag_config() -> fdl.Config[NestedClass]:
  """Config with shared reference (DAG structure)."""
  shared = fdl.Config(SimpleClass, x=99, y="shared")
  p1 = fdl.Config(NestedClass, child=shared, name="p1")
  p2 = fdl.Config(NestedClass, child=shared, name="p2")
  return fdl.Config(NestedClass, child=[p1, p2], name="root")


@pytest.fixture
def trainer_config() -> fdl.Config[Trainer]:
  """Complex trainer config for integration tests."""
  encoder = fdl.Config(Encoder, vocab_size=50000, hidden_dim=512)
  decoder = fdl.Config(Decoder, vocab_size=50000, hidden_dim=512)
  model = fdl.Config(Model, encoder=encoder, decoder=decoder)
  optimizer = fdl.Config(Optimizer, lr=0.0001)
  return fdl.Config(Trainer, model=model, optimizer=optimizer, max_epochs=100)
