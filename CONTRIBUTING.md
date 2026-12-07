# Contributing to Foliation Light Unification

## Local setup

```shell
uv sync
uv run pre-commit install
```

## Before opening a change

```shell
uv run pre-commit run --all-files
uv run pytest
```

Keep changes focused, include tests for changed behavior, and update
documentation when user-facing behavior changes.
