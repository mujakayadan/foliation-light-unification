---
paths:
  - "src/**/*.py"
  - "tests/**/*.py"
---

# Python conventions

- Manage dependencies and commands with uv.
- Keep imports at module scope.
- Use built-in generic types and `X | None` unions.
- Use Ruff for formatting and linting, ty for type checking, and pytest for
  tests.
- Run focused checks during development and the complete suite before handoff.
