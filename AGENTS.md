# Agent guide

## Stack

- Python 3.12
- uv for Python, environments, dependencies, and commands
- Ruff for linting and formatting
- ty for static type checking
- pytest for tests


## Commands

```shell
uv sync
uv run ruff format .
uv run ruff check .
uv run ty check
uv run pytest
uv run pre-commit run --all-files
```

## Conventions

- Add and remove dependencies with `uv add` and `uv remove`; do not edit
  `uv.lock` manually.
- Keep imports at module scope. Use inline imports only for a documented
  circular-dependency constraint.
- Use modern built-in types and `X | None` unions.
- Use Ruff only for formatting and linting.
- Add or update tests with every behavior change.
- Run the focused test while developing, then the complete quality suite.
- Never commit `.env`, credentials, tokens, or generated secrets.


- Use Context7 when current library or API documentation is needed.


- Use GitHub MCP for repository, issue, and pull-request work. Confirm
  consequential write operations with the user.


## Claims and verification

Every mathematical, physical, and empirical claim in `verify_5d_sfed.py`,
`verify_11d_unification.py`, and `docs/theory/` must be registered in
`src/foliation_light_unification/claim_ledger.py` with one of five explicit
statuses:

- `formal`: Machine-checked theorem or lemma in `lean/FoliationVerification/*.lean`.
  Use Lean 4 for any claim Mathlib can express; do not leave algebraic,
  kinematic, dimensional, or matrix-positivity claims as mere Python assertions.
- `derived`: Numerically computed or empirically evaluated by a named Python
  function or recorded experiment JSON (`experiments/*.json`), never a
  tautology or hardcoded formula check.
- `assumption`: Physical postulate, ansatz, or model hypothesis anchored to a
  citation key.
- `observational`: Empirical astrophysical, cosmological, or laboratory bound
  anchored to a citation key.
- `conjecture`: Open theoretical or scaling claim not yet proven or empirically
  closed.

Verification rules:

- Run `cd lean && lake build` and confirm zero `sorry`, `axiom`, or `admit` in
  `lean/`.
- Empirical claims need experiment arms with a baseline and multi-seed runs;
  failing or degenerate claims get new experiment arms rather than silent
  rewrites or tuning.
- Run `uv run pytest tests/test_claim_ledger.py` to verify ledger integrity,
  Lean theorem presence, zero-sorry/axiom compliance, and derived artifact
  paths.
