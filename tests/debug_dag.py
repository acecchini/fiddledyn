import collections
import os
import sys

import nemo_run as run

# Point to src
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../src")))

from fiddledyn.serializer import _tally_references


class Encoder:
  def __init__(self, dim):
    pass


class Head:
  def __init__(self, encoder):
    pass


class Model:
  def __init__(self, heads):
    pass


def debug_counts():
  print(">>> Debugging Reference Counts")

  # 1. Setup Diamond Pattern
  shared_enc = run.Config(Encoder, dim=512)
  head1 = run.Config(Head, encoder=shared_enc)
  head2 = run.Config(Head, encoder=shared_enc)
  model = run.Config(Model, heads=[head1, head2])

  print(f"ID(Model): {id(model)}")
  print(f"ID(Head1): {id(head1)}")
  print(f"ID(Head2): {id(head2)}")
  print(f"ID(Encoder): {id(shared_enc)}")

  # 2. Run Tally manually
  ref_counts = collections.defaultdict(int)
  visited = set()

  print("\n--- Running Tally ---")
  _tally_references(model, ref_counts, visited)

  # 3. Print Results
  print("\n--- Results ---")
  print(f"Count(Model): {ref_counts[id(model)]}")
  print(f"Count(Head1): {ref_counts[id(head1)]}")
  print(f"Count(Head2): {ref_counts[id(head2)]}")
  print(f"Count(Encoder): {ref_counts[id(shared_enc)]}")

  if ref_counts[id(head1)] > 1:
    print("\n[!] Head1 is referenced > 1 times. It will get an _id_.")
  else:
    print("\n[OK] Head1 count is 1.")


if __name__ == "__main__":
  debug_counts()
