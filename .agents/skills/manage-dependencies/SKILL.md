---
name: manage-dependencies
description: Manages Python dependencies and lockfiles with uv. Use when adding, removing, upgrading, or diagnosing project dependencies.
---

# Manage dependencies

1. Use `uv add <package>` for runtime dependencies.
2. Use `uv add --dev <package>` for development dependencies.
3. Use `uv remove <package>` to remove a dependency.
4. Use `uv lock --upgrade-package <package>` for a focused upgrade.
5. Run `uv lock --check` and the relevant tests after changes.

Do not edit `uv.lock` manually. Keep dependency changes focused and explain
constraints that are not self-evident.
