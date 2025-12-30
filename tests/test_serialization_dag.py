import os
import sys
import unittest

import nemo_run as run

from fiddledyn.serializer import config_to_dict

# Helpers
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../src")))


class Encoder:
  def __init__(self, dim):
    pass


class Head:
  def __init__(self, encoder):
    pass


class Model:
  def __init__(self, heads):
    pass


class Node:
  def __init__(self, child=None):
    pass


class TestDAGSerialization(unittest.TestCase):
  def test_diamond_pattern(self):
    """
        Structure:
              Model
             /     \
          Head1   Head2
             \\     /
             Encoder (Shared)
        """
    shared_enc = run.Config(Encoder, dim=512)
    head1 = run.Config(Head, encoder=shared_enc)
    head2 = run.Config(Head, encoder=shared_enc)
    model = run.Config(Model, heads=[head1, head2])

    data = config_to_dict(model)

    heads_list = data["heads"]
    h1_data = heads_list[0]
    h2_data = heads_list[1]

    # 1. Verify Structure
    # One head should have the full definition with _id_
    # The other should have _ref_

    enc1 = h1_data["encoder"]
    enc2 = h2_data["encoder"]

    # Determine which one was serialized first (order depends on list iteration)
    if "_id_" in enc1:
      definition, reference = enc1, enc2
    else:
      definition, reference = enc2, enc1

    self.assertIn("_id_", definition)
    self.assertEqual(definition["dim"], 512)

    self.assertIn("_ref_", reference)
    self.assertEqual(reference["_ref_"], definition["_id_"])

    # 2. Verify IDs are NOT spammed
    # 'Head' objects are only referenced once by the list.
    # They should NOT have _id_ in them.
    self.assertNotIn("_id_", h1_data)
    self.assertNotIn("_id_", h2_data)

  def test_cycle_detection(self):
    """
    Structure: A -> A (Self Reference)
    """
    node = run.Config(Node)
    node.child = node  # Cycle!

    # Without DAG support, this crashes with RecursionError
    data = config_to_dict(node)

    self.assertIn("_id_", data)
    self.assertIn("_ref_", data["child"])
    self.assertEqual(data["child"]["_ref_"], data["_id_"])


if __name__ == "__main__":
  unittest.main()
