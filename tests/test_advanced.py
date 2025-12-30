import contextlib
import os
import subprocess
import sys
import textwrap

# --- Configuration ---
DEMO_SCRIPT = os.path.join(os.path.dirname(__file__), "demo.py")
PYTHON_EXE = sys.executable


# --- Helpers ---
@contextlib.contextmanager
def temp_yaml(filename, content):
  clean_content = textwrap.dedent(content)
  with open(filename, "w") as f:
    f.write(clean_content)
  try:
    yield filename
  finally:
    if os.path.exists(filename):
      os.remove(filename)


def get_src_env():
  """Returns a dict with PYTHONPATH set to local src/ AND project root."""
  env = os.environ.copy()
  src_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "../src"))
  root_path = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))

  current_path = env.get("PYTHONPATH", "")
  new_path = f"{src_path}:{root_path}"
  if current_path:
    new_path += f":{current_path}"

  env["PYTHONPATH"] = new_path
  return env


def run_demo(args):
  """Runs the main demo.py script."""
  cmd = [PYTHON_EXE, DEMO_SCRIPT] + args
  result = subprocess.run(cmd, capture_output=True, text=True, env=get_src_env())
  if result.returncode != 0:
    print("\n[SUBPROCESS ERROR]")
    print(result.stderr)
    raise RuntimeError("Command failed")
  return result.stdout


# --- Tests ---


def test_positional_args():
  print("Test 5: Positional Arguments (_args_)...", end=" ")
  output = run_demo([
    "math_op={_target_: tests.demo.positional_math, _args_: [10, 5], operation: add}"
  ])
  assert "15" in output
  print("PASSED")


def test_serialization_round_trip():
  print("Test 6: Serialization (Dump -> Load)...", end=" ")

  dumper_script = """
import sys
import fiddledyn as dyn
if __name__ == "__main__":
    cfg = dyn.parse_cli()
    print(dyn.dump_yaml(cfg))
    """

  with open("tests/dumper_temp.py", "w") as f:
    f.write(dumper_script)

  try:
    # Run dumper
    cmd = [
      PYTHON_EXE,
      "tests/dumper_temp.py",
      "optimizer={_target_: tests.demo.Optimizer, lr: 0.99}",
    ]
    result = subprocess.run(cmd, capture_output=True, text=True, env=get_src_env())
    if result.returncode != 0:
      raise RuntimeError(result.stderr)

    generated_yaml = result.stdout
    assert "lr: 0.99" in generated_yaml
    assert "_target_: tests.demo.Optimizer" in generated_yaml

    # Load back
    with temp_yaml("round_trip.yaml", generated_yaml):
      output = run_demo(["-f", "round_trip.yaml"])
      assert "lr=0.99" in output

    print("PASSED")

  finally:
    if os.path.exists("tests/dumper_temp.py"):
      os.remove("tests/dumper_temp.py")


def test_missing_required_args():
  print("Test 7: Missing Required Args (Valid with bind_args=False)...", end=" ")

  # In strict mode, initializing a Config for a function with missing required args
  # might raise an error or warning depending on the backend version.
  # However, since Fiddle/NeMo Configs are partial by nature, this test mainly
  # ensures that we can parse a valid partial config without crashing.

  dumper_script = """
import fiddledyn as dyn
import traceback
try:
    # 'Head' requires 'encoder' but we don't provide it.
    # This should succeed during parsing because we are just building the graph.
    cfg = dyn.parse_cli()
    print("PARSE_SUCCESS")
except Exception:
    traceback.print_exc()
    """

  with open("tests/check_bind.py", "w") as f:
    f.write(dumper_script)

  try:
    # Head has a required 'encoder' arg. We omit it.
    cmd = [
      PYTHON_EXE,
      "tests/check_bind.py",
      "head={_target_: tests.demo.Head, num_classes: 10}",
    ]
    result = subprocess.run(cmd, capture_output=True, text=True, env=get_src_env())

    if "PARSE_SUCCESS" not in result.stdout:
      print("\n[ASSERT FAIL] Expected PARSE_SUCCESS but got:")
      print("--- STDOUT ---")
      print(result.stdout)
      print("--- STDERR ---")
      print(result.stderr)
      raise AssertionError("Parsing failed")

    print("PASSED")
  finally:
    if os.path.exists("tests/check_bind.py"):
      os.remove("tests/check_bind.py")


if __name__ == "__main__":
  print(">>> Running Advanced Tests\n")
  try:
    test_positional_args()
    test_serialization_round_trip()
    test_missing_required_args()
    print("\n>>> ALL ADVANCED TESTS PASSED")
  except Exception as e:
    print(f"\n!!! FAIL: {e}")
    sys.exit(1)
