# Project Context: FiddleDyn, a Dynamical Configuration Library based on Fiddle

## Environment & Architecture

- **Root Path:** `~/libraries/fiddledyn` (All paths relative to this root)
- **Python:** `3.12`
- **Package Manager:** [`uv`](https://docs.astral.sh/uv/)
- **Configuration:** `pyproject.toml` (Dependencies & Tooling), `ruff.toml` (Linter & Formatter configs), `pytest.toml` (Testing configs)
- **Dependency Source:** `.venv/lib/python3.12/site-packages/` (READ CODE SOURCE HERE)

### Repository Structure

```text
├── .github/
│   ├── actions/
│   │   └── environment/               # Composite action: installs uv, caches venv, syncs lockfile
│   └── workflows/
│       └── ci.yml                     # Main CI pipeline (Static Analysis + Tests)
├── .venv/                             # Virtual environment (Managed by uv)
│   └── lib/python3.12/site-packages/  # ALL external dependencies (kvikio, runtimekit, etc.) are located here
├── .envrc                             # Direnv configuration - We activate here the venv env and install pre-commit hooks
├── .env.xx                            # Environment variables (i.e. .env, .env.test)
├── notebooks/                         # Jupyter notebooks
├── src/                               # Main source code
├── tests/                             # Pytest suite
│   ├── conftest.py                    # tests main conftest file
├── pyproject.toml                     # Project definition
├── ruff.toml                          # Ruff configuration
├── pytest.toml                        # Pytest configuration
├── .pre-commit-config.yaml            # Git hooks configuration
├── README.md                          # Project overview
└── uv.lock                            # Lockfile
```

## Development Workflow

### 1. Code Quality (`ruff`)

Ruff is configured for both linting and formatting in `ruff.toml`.

```bash
ruff format                     # Format entire project
ruff check --fix                # Lint and auto-fix issues
```

### 2. Testing (`pytest`)

Test configuration is located in `pytest.toml`.

```bash
pytest tests/                                               # Run full suite
pytest tests/subdir/                                        # Run specific directory
pytest path/to/test_file.py                                 # Run specific file
pytest tests/.../test_file.py::test_func                    # Run test func `test_func` in `tests/.../test_file.py`
pytest tests/.../test_file.py::TestClass                    # Run all tests in class `TestClass` in `tests/.../test_file.py`
pytest tests/.../test_file.py::TestClass::test_method       # Run test method `test_method` in class `TestClass` in `tests/.../test_file.py`
pytest -k "keyword"                                         # Run tests matching keyword
```

### 4. Git Hooks (Pre-commit)

Quality checks run automatically via `.pre-commit-config.yaml`.

- **Single Source of Truth:**: The pre-commit hooks use the revisions given in `uv.lock` (this is achieved via `sync-with-uv` pre-commit hook) and configs in `pyproject.toml`, `ruff.toml` and `pytest.toml`.

| Trigger    | Tool          | Scope         | Description                                                                                 |
| :--------- | :------------ | :------------ | :------------------------------------------------------------------------------------------ |
| **Commit** | `ruff-format` | Staged files  | Enforces code style.                                                                        |
| **Commit** | `ruff-check`  | Staged files  | Lints and auto-fixes errors.                                                                |
| **Commit** | `pyright`     | **Full Repo** | Static type checking (reads all files, not just staged).                                    |
| **Push**   | `pytest`      | **Full Repo** | Runs the full test suite. This is for now commented as the test suite isn't implemented yet |

## CI Pipeline (GitHub Actions)

Defined in `.github/workflows/ci.yml`. Runs on `push` and `pull_request` events.

- **Single Source of Truth:** The pipeline uses `.github/actions/environment` to `uv sync --frozen` (i.e. sync from `uv.lock`). Tools such as `ruff`, `pyright` and `pytest` are configured via `pyproject.toml`, `ruff.toml`, and `pytest.toml`.

| Job                 | Tools             | Description                                                                               |
| :------------------ | :---------------- | :---------------------------------------------------------------------------------------- |
| **Static Analysis** | `ruff`, `pyright` | Runs format check, lint check, and type check. Uses GitHub annotations for inline errors. |
| **Tests**           | `pytest`          | Runs full suite with JUnit XML reporting (`test-results.xml`).                            |

## Testing Implementation Standards

We adhere to modern `pytest` standards with a focus on modularity, efficiency, and strict typing. Code should be concise: test exactly what is needed with the minimum amount of boilerplate.

### 1. Architectural Patterns

- **Session & Environment Hooks:** Use `conftest.py` hooks (e.g., `pytest_sessionstart`, `pytest_sessionfinish`) for heavy, session-wide environment setup (e.g., initializing global GPU contexts or cleanup). Do not put session logic inside individual test files.
- **Scoped Fixtures:** Heavy resources (datasets, models, specialized contexts) must be implemented as `scope="module"` or `scope="session"` fixtures in `conftest.py` to minimize initialization overhead.
- **Base Classes for Logic:** While `pytest` encourages functional tests, we use **Base Test Classes** (similar to `jax.test_util`) to encapsulate domain-specific assertions and repeated logic.
  - **Goal:** Keep test files DRY (Don't Repeat Yourself).
  - **Implementation:** Define a `FiddledynTest` base class in `tests/base.py`.

### 2. The `FiddledynTest` Base Class

All non-trivial test suites should inherit from a common base class to access shared assertion logic.

- **Location:** `tests/base.py`
- **Responsibilities:**
  - Custom Assertions: for example, `assertConfigsEqual`, `assertDictEqual`, etc...
  - Resource Cleanup: Automatic teardown of temporary file artifacts.

### 3. Coding Guidelines

- **Parametrization:**
  - NEVER write loops inside tests to check different inputs.
  - ALWAYS use `@pytest.mark.parametrize`.
  - **Requirement:** Use the `ids` argument to generate readable test names (e.g., `test_io[float32-1024]` instead of `test_io[0-1]`).

- **Markers & Skips:**
  - Use strict markers for hardware capabilities: `@pytest.mark.skipif(condition, reason=...)`.
  - Use `pytest.mark.xfail(strict=True)` for known bugs that are slated to be fixed.
  - Use custom markers (defined in `pytest.toml`) like `@pytest.mark.slow`.

- **Efficiency:**
  - **Avoid Over-Testing:** Do not test standard library or dependency functionality. Test _FiddleDyn's interaction_ with them.
  - **Cleanup:** Use the `tmp_path` fixture for file I/O. Never create files in the local directory.
