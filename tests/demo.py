# tests/demo.py
import os
import sys

# Ensure we can import the library from src/
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../src")))

from dataclasses import dataclass, field

import fiddle as fdl

import fiddledyn as dyn

# Add this to tests/demo.py


def positional_math(a, b, /, operation="add"):
  """
  a, b: Positional ONLY.
  operation: Keyword argument.
  """
  if operation == "add":
    return a + b
  return a * b


@dataclass
class Optimizer:
  name: str = "sgd"
  lr: float = 0.1


@dataclass
class Encoder:
  dim: int = 128


@dataclass
class Head:
  encoder: Encoder
  num_classes: int = 10


@dataclass
class Model:
  optimizer: Optimizer
  heads: list = field(default_factory=list)


if __name__ == "__main__":
  try:
    # 1. Parse
    cfg = dyn.parse_cli()

    # 2. Build
    instance = fdl.build(cfg)

    print("--- RESULT START ---")
    print(instance)

    # --- FIX: Unwrap the model if it's inside a dict ---
    # The CLI test often passes 'model=...' and 'shared_def=...', returning a dict.
    target_obj = instance
    if isinstance(instance, dict) and "model" in instance:
      target_obj = instance["model"]

    # 3. Print IDs for verification
    if hasattr(target_obj, "heads") and len(target_obj.heads) >= 2:
      # We access the unwrapped target_obj here
      print(f"HEAD_0_ENC_ID: {id(target_obj.heads[0].encoder)}")
      print(f"HEAD_1_ENC_ID: {id(target_obj.heads[1].encoder)}")

    print("--- RESULT END ---")

  except Exception:
    import traceback

    traceback.print_exc()
    sys.exit(1)
