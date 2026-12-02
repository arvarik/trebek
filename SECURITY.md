# Security policy

Trebek processes local video archives, writes to a SQLite database, and sends prompts and media snippets to external AI APIs using credentials stored in your `.env` file. Please report security issues privately so they can be fixed before public disclosure.

## Supported versions

Security fixes land on `main` and ship in the latest release. Upgrade to the latest PyPI package or container image before reporting an issue, and mention whether the problem still reproduces there.

| Version        | Gets security fixes |
| -------------- | ------------------- |
| Latest release | Yes                 |
| Older releases | No                  |

## Report a vulnerability

Do not share exploit details or sensitive tokens in a public issue or pull request. Report vulnerabilities privately in one of two ways:

- Email the maintainer at
  [arvind.arikatla@gmail.com](mailto:arvind.arikatla@gmail.com) with
  "Trebek security" in the subject.
- Use **Report a vulnerability** on the
  [Security tab](https://github.com/arvarik/trebek/security/advisories/new) to
  open a private GitHub security advisory.

Include the following details when you report:

1. The Trebek version (`trebek version` or commit SHA) and how you run it
   (native `pip`/`uv` install, Docker Compose, or `trebek run --docker`).
2. Relevant environment context (Python version, OS, CUDA setup, and
   non-secret configuration values such as `DB_PATH` or `--allow-cpu`).
3. Clear reproduction steps and the security impact.

The maintainer reviews every report, coordinates a fix and release timeline, and credits reporters in the advisory unless asked otherwise.

Non-sensitive hardening suggestions (such as stricter defaults or CI checks) can be opened directly as a [GitHub issue](https://github.com/arvarik/trebek/issues/new/choose).

## Scope

In scope:

- The `trebek` Python package, CLI (`trebek run`, `scan`, `search`, `export`, `doctor`, `clean`), database operations, and state machine.
- The official container image (`ghcr.io/arvarik/trebek`) and Docker orchestration (`trebek run --docker`).

Out of scope:

- Upstream services and third-party model weights (Google Gemini API, HuggingFace Hub, WhisperX, PyAnnote, PyTorch).
- SQLite database corruption caused by placing `trebek.db` on a network mount (NFS, SMB, CIFS) where POSIX advisory locks for WAL mode are unsupported.
- Automated scanner output without reproducible security impact.
