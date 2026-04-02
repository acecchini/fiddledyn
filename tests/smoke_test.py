"""Smoke test for built release artifacts."""

import fiddledyn as dyn


def main() -> None:
  """Validate that the installed package exposes its core public API."""
  assert dyn.Backend.FIDDLE == "fiddle"

  ctx = dyn.ParserContext(backend=dyn.Backend.FIDDLE)
  assert ctx.backend == dyn.Backend.FIDDLE

  assert callable(dyn.dict_to_config)
  assert callable(dyn.config_to_dict)
  assert callable(dyn.load_yaml)
  assert callable(dyn.dump_yaml)


if __name__ == "__main__":
  main()
