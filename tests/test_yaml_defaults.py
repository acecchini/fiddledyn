import os
import sys
import unittest

import nemo_run as run

# Ensure src is in path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../src")))

import fiddledyn as dyn


def trainer_conf(batch_size=32, epochs=10):
  pass


class TestYamlDefaults(unittest.TestCase):
  def test_yaml_sparse(self):
    """Test default behavior (sparse YAML)."""
    cfg = run.Config(trainer_conf, epochs=50)
    yaml_str = dyn.dump_yaml(cfg, include_defaults=False)

    # Fix: Assert strictly that we got a string back to satisfy Pyright
    assert yaml_str is not None

    print(f"\n--- Sparse YAML ---\n{yaml_str}")

    # 'epochs' should be there (explicit)
    self.assertIn("epochs: 50", yaml_str)
    # 'batch_size' should be missing (default)
    self.assertNotIn("batch_size", yaml_str)

  def test_yaml_verbose(self):
    """Test verbose behavior (defaults included)."""
    cfg = run.Config(trainer_conf, epochs=50)
    yaml_str = dyn.dump_yaml(cfg, include_defaults=True)

    # Fix: Assert strictly that we got a string back
    assert yaml_str is not None

    print(f"\n--- Verbose YAML ---\n{yaml_str}")

    # Both should be present
    self.assertIn("epochs: 50", yaml_str)
    self.assertIn("batch_size: 32", yaml_str)


if __name__ == "__main__":
  unittest.main()
