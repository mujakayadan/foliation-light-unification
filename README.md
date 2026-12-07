# Foliation Light Unification

Higher-dimensional light, foliation-preserving unification, and self-supervised physics discovery.

This Python 3.12 application is managed with
[uv](https://docs.astral.sh/uv/).

## Setup

```shell
uv sync
uv run pre-commit install
```


## Run

```shell
uv run python src/foliation_light_unification/main.py
```


## Quality checks

```shell
uv run pre-commit run --all-files
uv run pytest
```

## Agent integrations

`AGENTS.md` contains the shared project guidance.

Additional files were generated for: cursor, claude, codex.



MCP configuration contains server URLs only and stores no credentials. Sign in
through each selected client when prompted.


- Context7 provides current library documentation.


- GitHub MCP uses the full server endpoint and can perform write operations.
  Review tool approvals carefully and use the narrowest account permissions
  suitable for the repository.



## Apply template updates

Commit local changes, then run:

```shell
uvx copier update --trust
```
