---
name: verify-claims
description: Verifies Lean 4 formal proofs, zero-sorry/axiom compliance, and the claim ledger test suite. Use after modifying Lean proofs, verification scripts, or theoretical claims.
---

# Verify claims and formal proofs

Run, in order:

```shell
cd lean && lake build
git grep -n -E "\bsorry\b|^\s*axiom\b|\badmit\b" -- lean/
uv run pytest tests/test_claim_ledger.py
```

The `git grep` check must return zero hits (exit code 1). Fix any missing Lean
theorems, broken derived evidence paths, or ungrounded claim statuses before
proceeding.
