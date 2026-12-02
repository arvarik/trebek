# Contributing to Trebek

Trebek is a multimodal AI pipeline that turns raw J! episode recordings into a normalized SQLite dataset. Local GPU workers (FFmpeg, WhisperX, PyAnnote) transcribe and diarize audio, multi-pass Google Gemini calls extract and verify clues and visual context, and a deterministic Python state machine computes scores, wagers, and buzzer metrics.

See [README.md](README.md) for the project overview, [SETUP.md](SETUP.md) for deployment instructions, and [DESIGN.md](DESIGN.md) for the pipeline architecture.

## Set up a development environment

You need Python 3.11 or newer and [uv](https://docs.astral.sh/uv/) (or `pip`). You do **not** need a Gemini API key, HuggingFace token, or NVIDIA GPU to run the unit test suite or work on the CLI, database, and extraction logic—offline mock LLM mode (`TREBEK_MOCK_LLM=1` / `--mock-llm`) and `--allow-cpu` cover local testing.

```bash
git clone https://github.com/arvarik/trebek.git
cd trebek
uv sync --locked --extra dev
```

If you prefer `pip` and `make`:

```bash
python -m venv .venv
source .venv/bin/activate
make dev
```

Verify your environment with:

```bash
uv run trebek doctor --mock-llm
```

## Project layout

| Path | Purpose |
| ---- | ------- |
| `trebek/cli.py`, `trebek/cli_docker.py` | CLI parser (`run`, `scan`, `status`, `inspect`, `stats`, `retry`, `clean`, `export`, `search`, `doctor`, `version`) and `--docker` wrapper |
| `trebek/config.py` | Pydantic settings (`.env`), model aliases, pricing table, supported video extensions |
| `trebek/schemas.py`, `trebek/schema.sql` | Canonical Pydantic v2 episode contracts and 9-table SQLite + FTS5 schema |
| `trebek/state_machine.py` | Deterministic `TrebekStateMachine` for running scores, Coryat scores, Daily Doubles, and board control |
| `trebek/database/` | Actor-pattern `DatabaseWriter` (`asyncio.Queue`) and relational/FTS5 queries |
| `trebek/gpu/` | Warm-worker `ProcessPoolExecutor` pool, FFmpeg extraction, WhisperX/PyAnnote runner, hardware detection |
| `trebek/llm/` | Multi-pass Gemini extraction (speaker anchoring, manifest-verify-fill, verification, multimodal, mock mode) |
| `trebek/pipeline/` | Async orchestrator, file discovery, fingerprint deduplication, stage workers, cleanup |
| `trebek/analysis/` | Buzzer physics, syllable rate, embedding distance, and episode exporters |
| `trebek/ui/` | Rich console dashboards, status/inspect views, `trebek doctor`, help screens |
| `tests/` | Offline unit and integration tests (`analysis/`, `core/`, `database/`, `llm/`, `pipeline/`) |
| `scripts/` | Local validation and debugging utilities |

## Commands

Run the full quality gate before opening a pull request:

```bash
uv run ruff check .
uv run ruff format --check .
uv run mypy trebek/
uv run pytest tests/ -v --tb=short --cov=trebek --cov-report=term-missing --cov-fail-under=50
uv audit --locked
```

Equivalent `make` shortcuts (`make lint`, `make typecheck`, `make format`, `make test`, `make all`) also work inside an activated virtual environment.

## Make a change

1. Branch from `main` and open a pull request targeting `main`.
2. Keep each pull request focused on one cohesive change.
3. Add or update tests under `tests/` alongside code changes. Tests must run offline without real network calls or GPU hardware (mock Gemini, FFmpeg, and WhisperX boundaries as existing tests do).
4. Keep `trebek/` strict-typed (`mypy trebek/` runs with `strict = true` in `pyproject.toml`).
5. Route all SQLite writes through `DatabaseWriter` so async workers never race on SQLite locks, and keep game-rule arithmetic inside `TrebekStateMachine` rather than delegating arithmetic to LLMs.
6. Keep Ruff formatting (`line-length = 120`, `target-version = "py311"`) passing.
7. Update `README.md`, `SETUP.md`, or `DESIGN.md` when behavior or CLI flags change, and add a concise user-facing line under `[Unreleased]` in `CHANGELOG.md`.

## Continuous integration and security

- **CI (`.github/workflows/ci.yml`)**: Runs `Lint, types, and audit` (`ruff check`, `ruff format --check`, `mypy trebek/`, `uv audit --locked`), `test` on Python 3.11, 3.12, and 3.13 (requiring >=50% coverage), and `Workflow Security Lint (zizmor · actionlint)`.
- **CodeQL (`.github/workflows/codeql.yml`)**: Scans `actions` and `python` on pushes, scheduled weekly runs, and pull requests (including pull requests from forks).
- **Dependabot (`.github/dependabot.yml`)**: Proposes weekly Monday updates for `uv`, `github-actions`, and `docker` with a 7-day release cooldown, plus grouped security updates.
- **Releases (`.github/workflows/release.yml`)**: On `v*.*.*` tags reachable from `origin/main`, publishes distributions to PyPI via Trusted Publishers (OIDC), builds and scans the container image with Grype before pushing to `ghcr.io/arvarik/trebek`, and creates a GitHub Release titled `vX.X.X`.
- **Scorecard (`.github/workflows/scorecard.yml`)**: Runs OpenSSF Scorecard checks on `main`.

## Releases (maintainers)

1. Update the version in `pyproject.toml` and `trebek/__init__.py`, and move `[Unreleased]` entries in `CHANGELOG.md` under `## [X.Y.Z] - YYYY-MM-DD`.
2. Merge to `main`, then create and push a tag from `main`:
   ```bash
   git tag -a vX.Y.Z -m "vX.Y.Z"
   git push origin vX.Y.Z
   ```

## Reporting bugs and security issues

Open a [GitHub issue](https://github.com/arvarik/trebek/issues/new/choose) for bugs or feature requests. Never post vulnerabilities or API keys publicly—see [SECURITY.md](SECURITY.md) for private security reporting.

## License

Trebek is licensed under the [GNU AGPL-3.0](LICENSE), and contributions are licensed under the same terms.
