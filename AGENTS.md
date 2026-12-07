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
