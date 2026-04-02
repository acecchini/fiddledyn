"""Type definitions for FiddleDyn.

This module defines the Backend enum and type aliases used throughout
the library for working with both NeMo Run and Fiddle configuration systems.

NeMo Run is an optional dependency. When not installed, only the Fiddle
backend is available.
"""

from enum import StrEnum
from typing import TYPE_CHECKING, Any

import fiddle as fdl

# NeMo Run is optional - try to import it
try:
  import nemo_run as run  # pyright: ignore[reportUnusedImport]

  HAS_NEMO_RUN = True
except ImportError:
  run = None  # type: ignore[assignment]
  HAS_NEMO_RUN = False


class Backend(StrEnum):
  """Backend configuration system selector.

  FiddleDyn supports two configuration backends:
  - NEMO: Uses nemo_run.Config and nemo_run.Partial (requires nemo_run)
  - FIDDLE: Uses fiddle.Config and fiddle.Partial

  The backend determines which type of config objects are created
  when parsing YAML files or dictionaries.

  Example:
      >>> from fiddledyn import Backend, ParserContext
      >>> ctx = ParserContext(backend=Backend.NEMO)
      >>> # All configs will be nemo_run.Config instances

      >>> ctx = ParserContext(backend=Backend.FIDDLE)
      >>> # All configs will be fiddle.Config instances

  Note:
      The NEMO backend requires nemo_run to be installed:
      ``pip install fiddledyn[nemo]``
  """

  NEMO = "nemo"
  FIDDLE = "fiddle"


def check_nemo_available() -> None:
  """Raise ImportError if nemo_run is not available."""
  if not HAS_NEMO_RUN:
    raise ImportError(
      "nemo_run is required for the NEMO backend. "
      "Install it with: pip install fiddledyn[nemo]"
    )


# Type aliases - simplified to avoid complexity with optional nemo_run
if TYPE_CHECKING:
  from typing import TypeAlias

  # When type checking, we assume nemo_run is available
  import nemo_run as nemo_run_module

  ConfigLike: TypeAlias = (
    nemo_run_module.Config | nemo_run_module.Partial | fdl.Config | fdl.Partial
  )
  NemoConfigLike: TypeAlias = nemo_run_module.Config | nemo_run_module.Partial
  FiddleConfigLike: TypeAlias = fdl.Config | fdl.Partial
else:
  # At runtime, these are just Any
  ConfigLike = Any
  NemoConfigLike = Any
  FiddleConfigLike = Any
