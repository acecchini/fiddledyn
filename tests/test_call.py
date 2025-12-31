import os
import sys
import unittest

import nemo_run as run

# Ensure src is in path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../src")))

from fiddledyn.parser import dict_to_config


class TestCallFlag(unittest.TestCase):
  def test_call_true_default(self):
    """Test standard behavior: _target_ creates a Config object."""
    data = {"_target_": "builtins.dict", "a": 1}
    cfg = dict_to_config(data)

    # Should be a Config object
    self.assertIsInstance(cfg, run.Config)
    self.assertEqual(cfg.a, 1)

  def test_call_false_returns_class(self):
    """Test _call_: False returns the raw class reference."""
    data = {
      "_target_": "builtins.dict",
      "_call_": False,
      # Arguments should be ignored when not calling
      "a": 1,
      "_args_": [10, 20],
    }
    obj = dict_to_config(data)

    # Should be the raw 'dict' type, NOT a Config object
    self.assertIs(obj, dict)
    self.assertNotIsInstance(obj, run.Config)

  def test_call_false_nested(self):
    """Test passing a raw class as an argument to another config."""
    data = {
      "_target_": "nemo_run.Config",
      "fn_or_cls": {"_target_": "builtins.dict", "_call_": False},
      "x": 10,
    }
    # This effectively creates: run.Config(dict, x=10)
    cfg = dict_to_config(data)

    self.assertIsInstance(cfg, run.Config)
    # The argument 'fn_or_cls' should be the actual dict class
    self.assertIs(cfg.fn_or_cls, dict)
    self.assertEqual(cfg.x, 10)

  def test_call_false_ignores_partial(self):
    """Test that _call_: False takes precedence over _partial_."""
    data = {
      "_target_": "builtins.dict",
      "_call_": False,
      "_partial_": True,  # Should be ignored
    }
    obj = dict_to_config(data)

    # Should still be the raw class, not a Partial or factory
    self.assertIs(obj, dict)
    self.assertNotIsInstance(obj, run.Partial)

  def test_mixed_list(self):
    """Test a list containing both objects and references."""
    data = [
      {"_target_": "builtins.dict", "a": 1},  # Config(dict)
      {"_target_": "builtins.list", "_call_": False},  # list (class)
    ]
    result = dict_to_config(data)

    self.assertIsInstance(result[0], run.Config)
    self.assertIs(result[1], list)


if __name__ == "__main__":
  unittest.main()
