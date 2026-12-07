---
name: verify-python
description: Verifies Python changes with formatting, linting, type checking, and tests. Use after implementation or when asked to validate the project.
---

# Verify Python changes

Run, in order:

```shell
uv run ruff format --check .
uv run ruff check .
uv run ty check
uv run pytest
uv lock --check
```

Fix failures caused by the current change and rerun the failing command. Report
pre-existing or environment-dependent failures separately.
