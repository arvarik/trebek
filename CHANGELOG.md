# Changelog

All notable user-facing changes to Trebek are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Security

- Upgraded locked Python dependencies in `uv.lock` and widened the `ruff` constraint in `pyproject.toml`, resolving all known vulnerabilities reported by `uv audit`.
- Hardened GitHub Actions workflows with SHA-pinned actions, top-level read-only permissions, `persist-credentials: false`, `zizmor` + `actionlint` workflow linting, fork-PR-safe CodeQL analysis, and OpenSSF Scorecard.
- Added OS package upgrades (`apt-get upgrade -y`), SHA-pinned base image digests, and Grype vulnerability scanning for container releases.
- Added Dependabot configuration for `uv`, `github-actions`, and `docker` with a 7-day cooldown and grouped security updates.

### Changed

- Updated CI to test Python 3.11, 3.12, and 3.13 and run `ruff`, `mypy`, and `uv audit` via `uv`.
- Moved release container builds in `.github/workflows/release.yml` onto `ubuntu-latest` with disk cleanup, `origin/main` ancestry checks, and automated GitHub Release creation.
- Added `SECURITY.md`, `CONTRIBUTING.md`, `CHANGELOG.md`, and structured GitHub issue templates.

## [1.2.0] - 2026-09-08

### Added

- Pre-flight diagnostics command `trebek doctor` (`--check-api`, `--json`, `--mock-llm`) validating Python, FFmpeg/FFprobe, CUDA/MPS hardware, SQLite WAL locks, and API credentials.
- Offline zero-cost execution via `trebek run --mock-llm` (`TREBEK_MOCK_LLM=1`).
- New operator CLI subcommands: `trebek status` (`--watch`, `--json`), `trebek inspect <episode_id>`, `trebek clean` (`--apply`), `trebek export` (`md`, `json`, `csv`), and FTS5-backed `trebek search <query>`.
- `DATABASE_PATH` environment variable alias for `db_path`, automatic parent directory creation, and `reset_warm_models` GPU cache helper alias.
- Canonical `gemini-flash` alias resolving to `gemini-3.8-flash` and `gemini-embedding-001` (768-dimensional) embedding support.

### Changed

- Replaced pipeline polling delays with event-driven `asyncio.Event` orchestration, batched relational SQLite commits, and `clues_fts` full-text search synchronization triggers.
- Enforced fingerprint-based deduplication in `pipeline_state` and forward-only `schema_version` tracking.

### Fixed

- Guarded Pass 3 multimodal latency calculations when `host_finish_timestamp_ms` is missing and bounded file-polling loops cleanly.
- Handled non-string speaker values during transcript formatting and added plural response normalization.
- Replaced synchronous blocking I/O in the live stats dashboard with async event loop execution.

## [1.1.8] - 2026-04-29

### Fixed

- Resolved Stage 3.5 (Stage 5.5) verification failures and pipeline ingestion counter bugs.

## [1.1.5] - 2026-04-28

### Added

- Post-extraction **Verify & Correct** pass cross-validating clues and normalizing responses against transcript context while preserving `is_verified` and `original_response` metadata.

## [1.1.0] - 2026-04-28

### Added

- **Manifest-Verify-Fill** multi-pass extraction architecture with round-split manifests, targeted gap filling, category discovery fallback, and Final J! elimination handling.

## [1.0.0] - 2026-04-28

### Added

- First stable release of Trebek (`trebek` CLI, `trebek run --docker`, Docker Compose GPU deployment, PyPI and GHCR publishing).
- Five-stage extraction pipeline combining FFmpeg, WhisperX + PyAnnote diarization, multi-pass Gemini extraction, deterministic `TrebekStateMachine` scoring (including Coryat and True Daily Doubles), and actor-serialized SQLite persistence.

[unreleased]: https://github.com/arvarik/trebek/compare/v1.2.0...HEAD
[1.2.0]: https://github.com/arvarik/trebek/compare/v1.1.8...v1.2.0
[1.1.8]: https://github.com/arvarik/trebek/compare/v1.1.5...v1.1.8
[1.1.5]: https://github.com/arvarik/trebek/compare/v1.1.0...v1.1.5
[1.1.0]: https://github.com/arvarik/trebek/compare/v1.0.0...v1.1.0
[1.0.0]: https://github.com/arvarik/trebek/releases/tag/v1.0.0
