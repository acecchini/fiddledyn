import os
import sys
import unittest

import nemo_run as run

# Ensure src is in path to test local changes
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../src")))

from fiddledyn.serializer import config_to_dict


# Dummy classes for testing
class MyModel:
  def __init__(self, encoder, heads):
    pass


class Encoder:
  def __init__(self, dim):
    pass


class Head:
  def __init__(self, dim):
    pass


def my_func(a, b, /, c=1):
  pass


class TestSerialization(unittest.TestCase):
  def test_basic_serialization(self):
    """Test simple Config -> Dict conversion."""
    cfg = run.Config(Encoder, dim=128)
    data = config_to_dict(cfg)

    expected_target = f"{Encoder.__module__}.{Encoder.__qualname__}"
    self.assertEqual(data["_target_"], expected_target)
    self.assertEqual(data["dim"], 128)

  def test_positional_args_serialization(self):
    """Test that positional args are captured in _args_."""
    cfg = run.Config(my_func, 10, 20, c=5)
    data = config_to_dict(cfg)

    expected_target = f"{my_func.__module__}.{my_func.__qualname__}"
    self.assertEqual(data["_target_"], expected_target)

    # Verify _args_ reconstruction
    self.assertIn("_args_", data)
    self.assertEqual(data["_args_"], [10, 20])
    self.assertEqual(data["c"], 5)

  def test_nested_list_serialization(self):
    """Test serialization of lists containing configs."""
    head1 = run.Config(Head, dim=64)
    head2 = run.Config(Head, dim=32)
    cfg = run.Config(MyModel, encoder=None, heads=[head1, head2])

    data = config_to_dict(cfg)
    expected_head_target = f"{Head.__module__}.{Head.__qualname__}"

    self.assertIsInstance(data["heads"], list)
    self.assertEqual(len(data["heads"]), 2)
    self.assertEqual(data["heads"][0]["_target_"], expected_head_target)
    self.assertEqual(data["heads"][0]["dim"], 64)

  def test_dag_reference_serialization(self):
    """Test that shared objects use _id_ and _ref_ (Diamond Pattern)."""
    shared_enc = run.Config(Encoder, dim=512)
    # Create a diamond: Model -> [Head1, Head2] -> Shared Encoder
    # To force sharing, we must ensure the encoder is referenced > 1 times.
    # Here: Referenced by head1, head2.
    head1 = run.Config(Head, dim=shared_enc)
    head2 = run.Config(Head, dim=shared_enc)
    root = run.Config(MyModel, encoder=None, heads=[head1, head2])

    data = config_to_dict(root)

    h1 = data["heads"][0]
    h2 = data["heads"][1]

    # One should define the object (with _id_), the other should ref it
    enc1 = h1["dim"]
    enc2 = h2["dim"]

    # Check that one is a definition and one is a reference
    is_ref_1 = "_ref_" in enc1
    is_ref_2 = "_ref_" in enc2

    self.assertTrue(is_ref_1 or is_ref_2, "One occurrence must be a reference")
    self.assertFalse(is_ref_1 and is_ref_2, "One occurrence must be the definition")

    # If enc1 is the definition, check values
    definition = enc1 if not is_ref_1 else enc2
    reference = enc1 if is_ref_1 else enc2

    self.assertIn("_id_", definition)
    self.assertEqual(definition["dim"], 512)
    self.assertEqual(reference["_ref_"], definition["_id_"])


if __name__ == "__main__":
  unittest.main()
