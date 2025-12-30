import os
import sys
import unittest

import nemo_run as run

# Ensure src is in path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../src")))

from fiddledyn.serializer import config_to_dict


def simple_func(a, b=42, c="default"):
  pass


class TestDefaults(unittest.TestCase):
  def test_without_defaults(self):
    # Only 'a' is set
    cfg = run.Config(simple_func, a=10)

    data = config_to_dict(cfg, include_defaults=False)

    self.assertEqual(data["a"], 10)
    self.assertNotIn("b", data)
    self.assertNotIn("c", data)

  def test_with_defaults(self):
    # Only 'a' is set
    cfg = run.Config(simple_func, a=10)

    # Enable flag
    data = config_to_dict(cfg, include_defaults=True)

    self.assertEqual(data["a"], 10)
    self.assertEqual(data["b"], 42)
    self.assertEqual(data["c"], "default")

  def test_partial_defaults(self):
    # 'a' and 'c' set, 'b' relies on default
    cfg = run.Config(simple_func, a=10, c="overridden")

    data = config_to_dict(cfg, include_defaults=True)

    self.assertEqual(data["a"], 10)
    self.assertEqual(data["b"], 42)
    self.assertEqual(data["c"], "overridden")


if __name__ == "__main__":
  unittest.main()
