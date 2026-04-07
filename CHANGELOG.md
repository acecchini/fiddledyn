# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project follows [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- Added this changelog to track released and unreleased changes from the start
  of the project.
- Added a `prek`-based Git hook stack covering secret scanning, lock syncing,
  TOML/YAML validation, Ruff, typos, markdown linting, shell checks, Pyright,
  and pytest.

### Changed

- Raised the Python requirement to `>=3.10,<3.13` and refreshed the project
  toolchain around `uv 0.11.3`, `uv_build 0.11.3`, newer Ruff, and the new
  dependency-group layout.
- Switched hook management from the earlier pre-commit setup to `prek`, and
  installed hook shims for `pre-commit`, `pre-push`, `commit-msg`,
  `post-checkout`, `post-merge`, and `post-rewrite`.
- Expanded the Ruff configuration substantially, then tuned the ignore set and
  per-file ignores to match the current codebase and test style instead of
  forcing a large refactor.
- Switched Markdown formatting to `prettier` and relaxed the markdownlint rules
  that were too noisy for the existing project docs.

### Fixed

- Replaced the broken `fiddle` Git commit dependency with publishable PyPI
  dependency specifiers, which makes `uv sync --upgrade` succeed again.
- Updated the optional `nemo-run` dependency declarations to use normal PyPI
  version constraints.
- Added explicit UTF-8 encodings in YAML I/O helpers and cleaned up a few small
  utility and serializer issues surfaced by the stricter lint rules.
- Added the post-`v0.0.1` publish workflow and smoke-test path needed for
  future releases.

## [0.0.1] - 2026-04-02

This release captures all project work from repository creation through the
first tagged/public release.

### Added

- Initial `fiddledyn` package structure, core library implementation, and
  project environment setup.
- YAML loading and dumping helpers, CLI parsing, nested override handling, and
  configuration parsing/serialization APIs.
- DAG-style reference handling with parser/serialization contexts.
- Public API helpers such as `resolve_target`.
- Support for `_call_: false` so raw callables can be represented and
  round-tripped in configuration trees.
- Support for serializing builtins, bound methods, and C-extension-backed
  callables more robustly.
- Optional `nemo-run` support while keeping the core library usable with
  Fiddle alone.
- Early and then expanded test coverage for the parser, serializer, round-trip
  behavior, and API surface.
- Initial CI and hook automation, followed by multiple updates to the Git hook
  and pre-commit setup.
- Project-level assistant/context files such as `CLAUDE.md`.
- Pyright stubs for the optional `nemo_run` import path so static analysis can
  run cleanly without the optional package installed.

### Changed

- Refactored the core source layout and public API surface, with corresponding
  README updates.
- Switched the default backend from `nemo` to `fiddle`.
- Made `nemo-run` an optional dependency instead of a required one.
- Cleaned up local environment tracking and formatting around the release prep.

### Fixed

- Improved callable serialization/deserialization for `_call_: false` cases.
- Added the `deep_defaults` control for serialization helpers.
- Improved type-checking compatibility around the optional `nemo_run` backend.

[Unreleased]: https://github.com/acecchini/fiddledyn/compare/v0.0.1...HEAD
[0.0.1]: https://github.com/acecchini/fiddledyn/releases/tag/v0.0.1
