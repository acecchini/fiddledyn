"""Base test class for FiddleDyn tests."""

from typing import Any

import fiddle as fdl
import nemo_run as run


class FiddledynTest:
  """Base test class providing common assertion methods."""

  def assertConfigsEqual(self, cfg1: Any, cfg2: Any, msg: str | None = None) -> None:
    """Assert that two Config objects are structurally equivalent."""
    assert type(cfg1) is type(cfg2), (
      msg or f"Type mismatch: {type(cfg1).__name__} vs {type(cfg2).__name__}"
    )

    if isinstance(cfg1, (run.Config, run.Partial, fdl.Config, fdl.Partial)):
      assert cfg1.__fn_or_cls__ == cfg2.__fn_or_cls__, (
        msg or f"Target mismatch: {cfg1.__fn_or_cls__} vs {cfg2.__fn_or_cls__}"
      )
      args1 = cfg1.__arguments__
      args2 = cfg2.__arguments__
      assert set(args1.keys()) == set(args2.keys()), (
        msg or f"Argument keys mismatch: {set(args1.keys())} vs {set(args2.keys())}"
      )
      for key in args1:
        self.assertConfigsEqual(args1[key], args2[key], msg)
    elif isinstance(cfg1, dict):
      assert set(cfg1.keys()) == set(cfg2.keys()), (
        msg or f"Dict keys mismatch: {set(cfg1.keys())} vs {set(cfg2.keys())}"
      )
      for key in cfg1:
        self.assertConfigsEqual(cfg1[key], cfg2[key], msg)
    elif isinstance(cfg1, (list, tuple)):
      assert len(cfg1) == len(cfg2), (
        msg or f"Length mismatch: {len(cfg1)} vs {len(cfg2)}"
      )
      for item1, item2 in zip(cfg1, cfg2, strict=True):
        self.assertConfigsEqual(item1, item2, msg)
    else:
      assert cfg1 == cfg2, msg or f"Value mismatch: {cfg1} vs {cfg2}"

  def assertDictEqual(
    self, dict1: dict[str, Any], dict2: dict[str, Any], msg: str | None = None
  ) -> None:
    """Assert that two dictionaries are equal."""
    assert dict1 == dict2, msg or f"Dict mismatch: {dict1} vs {dict2}"

  def assertIsConfig(self, obj: Any, msg: str | None = None) -> None:
    """Assert that obj is a Config (not Partial)."""
    assert isinstance(obj, (run.Config, fdl.Config)), (
      msg or f"Expected Config, got {type(obj).__name__}"
    )
    assert not isinstance(obj, (run.Partial, fdl.Partial)), (
      msg or "Expected Config, got Partial"
    )

  def assertIsPartial(self, obj: Any, msg: str | None = None) -> None:
    """Assert that obj is a Partial."""
    assert isinstance(obj, (run.Partial, fdl.Partial)), (
      msg or f"Expected Partial, got {type(obj).__name__}"
    )

  def assertHasTarget(
    self, cfg: Any, expected_target: type | str, msg: str | None = None
  ) -> None:
    """Assert that a Config has the expected target."""
    assert isinstance(cfg, (run.Config, run.Partial, fdl.Config, fdl.Partial)), (
      msg or f"Expected Config/Partial, got {type(cfg).__name__}"
    )
    target = cfg.__fn_or_cls__
    if isinstance(expected_target, str):
      actual_name = f"{target.__module__}.{target.__qualname__}"
      assert expected_target in actual_name, (
        msg or f"Target mismatch: {actual_name} does not contain {expected_target}"
      )
    else:
      assert target == expected_target, (
        msg or f"Target mismatch: {target} vs {expected_target}"
      )
