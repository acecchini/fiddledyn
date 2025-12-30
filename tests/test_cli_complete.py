import contextlib
import os
import re
import subprocess
import sys
import textwrap

# --- Configuration ---
DEMO_SCRIPT = os.path.join(os.path.dirname(__file__), "demo.py")
PYTHON_EXE = sys.executable


# --- Helpers ---
@contextlib.contextmanager
def temp_yaml(filename, content):
  """Writes content to file, stripping leading indentation to ensure valid YAML."""
  clean_content = textwrap.dedent(content)
  with open(filename, "w") as f:
    f.write(clean_content)
  try:
    yield filename
  finally:
    if os.path.exists(filename):
      os.remove(filename)


def run_fiddledyn(args):
  """Runs the demo script with proper PYTHONPATH."""
  cmd = [PYTHON_EXE, DEMO_SCRIPT] + args

  # Fix PYTHONPATH so tests.demo is resolvable
  env = os.environ.copy()
  project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
  current_path = env.get("PYTHONPATH", "")
  env["PYTHONPATH"] = f"{project_root}:{current_path}" if current_path else project_root

  # Run process
  result = subprocess.run(cmd, capture_output=True, text=True, env=env)

  if result.returncode != 0:
    print(f"\n[SUBPROCESS ERROR] (Return Code: {result.returncode})")
    print("--- STDERR ---")
    print(result.stderr)
    print("--------------")
    raise RuntimeError(f"Command failed: {' '.join(cmd)}")
  return result.stdout


# --- Tests ---


def test_at_operator_basic():
  print("Test 1: Basic @file operator...", end=" ")
  yaml_content = """
    _target_: tests.demo.Optimizer
    name: "AdamW"
    lr: 0.005
    """
  with temp_yaml("opt.yaml", yaml_content):
    output = run_fiddledyn([
      "model={_target_: tests.demo.Model}",
      "model.optimizer=@opt.yaml",
    ])
    try:
      assert "name='AdamW'" in output
      assert "lr=0.005" in output
    except AssertionError:
      print("\n[ASSERT FAIL] Output mismatch:")
      print(output)
      raise
    print("PASSED")


def test_at_operator_with_override():
  print("Test 2: @file load with override...", end=" ")
  yaml_content = """
    _target_: tests.demo.Optimizer
    name: "AdamW"
    lr: 0.005
    """
  with temp_yaml("opt.yaml", yaml_content):
    output = run_fiddledyn([
      "model={_target_: tests.demo.Model}",
      "model.optimizer=@opt.yaml",
      "model.optimizer.lr=1.0",
    ])
    try:
      assert "name='AdamW'" in output
      assert "lr=1.0" in output
    except AssertionError:
      print("\n[ASSERT FAIL] Output mismatch:")
      print(output)
      raise
    print("PASSED")


def test_dag_across_files():
  print("Test 3: Cross-file DAG...", end=" ")

  encoder_yaml = """
    _target_: tests.demo.Encoder
    _id_: shared_enc
    dim: 512
    """
  head_a_yaml = """
    _target_: tests.demo.Head
    encoder: {_ref_: shared_enc}
    num_classes: 10
    """
  head_b_yaml = """
    _target_: tests.demo.Head
    encoder: {_ref_: shared_enc}
    num_classes: 20
    """

  with (
    temp_yaml("enc.yaml", encoder_yaml),
    temp_yaml("head_a.yaml", head_a_yaml),
    temp_yaml("head_b.yaml", head_b_yaml),
  ):
    output = run_fiddledyn([
      "model={_target_: tests.demo.Model}",
      "model.optimizer={_target_: tests.demo.Optimizer}",
      "model.heads.0=@head_a.yaml",
      "model.heads.1=@head_b.yaml",
      "shared_def=@enc.yaml",
    ])

    match_a = re.search(r"HEAD_0_ENC_ID: (\d+)", output)
    match_b = re.search(r"HEAD_1_ENC_ID: (\d+)", output)

    if not match_a or not match_b:
      print("\n[TEST FAIL] Could not find IDs in output.")
      print(output)
      raise ValueError("Regex match failed")

    id_a = match_a.group(1)
    id_b = match_b.group(1)

    assert id_a == id_b, f"IDs did not match: {id_a} vs {id_b}"
    print("PASSED")


def test_full_mix_override():
  print("Test 4: Complex Mix...", end=" ")
  factory_yaml = """
    _target_: tests.demo.Model
    optimizer:
      _target_: tests.demo.Optimizer
      name: "BaseOpt"
      lr: 0.1
    heads: []
    """
  head_yaml = """
    _target_: tests.demo.Head
    encoder: {_target_: tests.demo.Encoder, dim: 64}
    num_classes: 5
    """

  with temp_yaml("base.yaml", factory_yaml), temp_yaml("new_head.yaml", head_yaml):
    output = run_fiddledyn([
      "-f",
      "base.yaml",
      # NO 'model.' prefix
      "optimizer.name=ModifiedBase",
      "heads.0=@new_head.yaml",
      "heads.0.num_classes=999",
      # Inline dict with correct encoder
      "heads.1={_target_: tests.demo.Head, num_classes: 2, encoder: {_target_: tests.demo.Encoder, dim: 32}}",
    ])

    try:
      assert "name='ModifiedBase'" in output
      assert "num_classes=999" in output
      assert "dim=64" in output
      assert "num_classes=2" in output
      assert "dim=32" in output
    except AssertionError:
      print("\n[ASSERT FAIL] Output mismatch. Got:")
      print(output)
      raise
    print("PASSED")


if __name__ == "__main__":
  print(f">>> Running Tests on {DEMO_SCRIPT}\n")
  try:
    test_at_operator_basic()
    test_at_operator_with_override()
    test_dag_across_files()
    test_full_mix_override()
    print("\n>>> ALL TESTS PASSED SUCCESSFULLY")
  except AssertionError:
    print("\n!!! FAIL: Assertion failed (see output above)")
    sys.exit(1)
  except Exception as e:
    print(f"\n!!! FAIL: {e}")
    sys.exit(1)
