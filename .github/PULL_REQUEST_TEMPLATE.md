## Description

Please include a summary of the change and which issue is fixed. Include relevant motivation, pipeline context, and any dependency updates.

Fixes # (issue)

## Type of change

Please delete options that are not relevant.

- [ ] Bug fix (non-breaking change which fixes an issue)
- [ ] New feature (non-breaking change which adds functionality)
- [ ] Breaking change (fix or feature that would cause existing functionality to not work as expected)
- [ ] Security, CI, or dependency update
- [ ] Documentation update

## How Has This Been Tested?

Please describe the tests and checks you ran to verify your changes:

- [ ] `uv run pytest tests/ -v --tb=short --cov=trebek --cov-report=term-missing --cov-fail-under=50` passes
- [ ] `uv run ruff check .` and `uv run ruff format --check .` pass
- [ ] `uv run mypy trebek/` passes
- [ ] `uv audit --locked` passes

## Checklist

- [ ] My code follows the style guidelines of this project (`CONTRIBUTING.md`)
- [ ] I have performed a self-review of my own code
- [ ] I have commented my code, particularly in hard-to-understand areas
- [ ] I have made corresponding changes to the documentation (`README.md`, `SETUP.md`, `DESIGN.md`, `CHANGELOG.md`)
- [ ] My changes generate no new warnings
- [ ] I have added offline tests that prove my fix is effective or that my feature works
- [ ] New and existing unit tests pass locally with my changes
