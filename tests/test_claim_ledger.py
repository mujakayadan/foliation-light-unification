"""Integrity tests for the machine-checked claim ledger and Lean 4 proofs."""

from __future__ import annotations

import importlib
import re
from pathlib import Path

from pytest import CaptureFixture

from foliation_light_unification import verify_5d_sfed, verify_11d_unification
from foliation_light_unification.claim_ledger import (
    CLAIMS,
    VALID_STATUSES,
    claims_by_status,
    format_claim_line,
    get_claim,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
LEAN_DIR = REPO_ROOT / "lean"
THEORY_DIR = REPO_ROOT / "docs" / "theory"

FORBIDDEN_LEAN_PATTERN = re.compile(r"\bsorry\b|^\s*axiom\b|\badmit\b", re.MULTILINE)


def _iter_lean_source_files() -> list[Path]:
    """Return tracked/source Lean files under lean/, excluding .lake build dirs."""
    if not LEAN_DIR.is_dir():
        return []
    return sorted(
        path for path in LEAN_DIR.rglob("*.lean") if ".lake" not in path.parts
    )


def test_claim_metadata_and_statuses_valid() -> None:
    """Every registered claim has a unique ID, valid status, and non-empty fields."""
    assert len(CLAIMS) > 0
    seen: set[str] = set()
    theory_text = "\n".join(
        p.read_text(encoding="utf-8") for p in sorted(THEORY_DIR.glob("*.md"))
    )

    for claim in CLAIMS:
        assert claim.identifier
        assert claim.identifier not in seen, f"Duplicate ID: {claim.identifier}"
        seen.add(claim.identifier)
        assert claim.statement.strip()
        assert claim.status in VALID_STATUSES, f"Invalid status: {claim.status}"
        assert claim.evidence.strip()
        assert get_claim(claim.identifier) == claim
        assert f"[{claim.status.upper()}]" in format_claim_line(claim.identifier)

        if claim.status in ("assumption", "observational"):
            assert claim.evidence in theory_text, (
                f"Citation key {claim.evidence!r} for {claim.identifier} not found "
                f"in docs/theory/*.md"
            )


def test_formal_claims_exist_in_lean() -> None:
    """Every formal claim maps to a theorem or lemma in lean/**/*.lean."""
    lean_files = _iter_lean_source_files()
    assert lean_files, "Expected Lean 4 source files under lean/"

    formal_claims = [c for c in CLAIMS if c.status == "formal"]
    assert formal_claims, "Expected at least one formal claim in ledger"

    for claim in formal_claims:
        parts = claim.evidence.split(".")
        thm_name = parts[-1]
        decl_pattern = re.compile(rf"\b(?:theorem|lemma)\s+{re.escape(thm_name)}\b")

        if len(parts) > 1:
            candidate_file = LEAN_DIR.joinpath(*parts[:-1]).with_suffix(".lean")
            assert candidate_file.is_file(), (
                f"Expected Lean module {candidate_file} for {claim.identifier}"
            )
            text = candidate_file.read_text(encoding="utf-8")
            assert decl_pattern.search(text), (
                f"Theorem/lemma {thm_name!r} not found in {candidate_file}"
            )
        else:
            assert any(
                decl_pattern.search(p.read_text(encoding="utf-8")) for p in lean_files
            ), f"Theorem/lemma {thm_name!r} not found in any lean/**/*.lean file"


def test_lean_contains_no_sorry_axiom_or_admit() -> None:
    """Lean sources must contain zero sorry, axiom, or admit declarations."""
    lean_files = _iter_lean_source_files()
    assert lean_files, "Expected Lean 4 source files under lean/"

    for path in lean_files:
        text = path.read_text(encoding="utf-8")
        match = FORBIDDEN_LEAN_PATTERN.search(text)
        assert match is None, f"Forbidden Lean token {match.group(0)!r} found in {path}"


def test_derived_evidence_paths_exist() -> None:
    """Every derived claim points to an existing script/function or JSON file."""
    derived_claims = [c for c in CLAIMS if c.status == "derived"]
    assert derived_claims, "Expected at least one derived claim in ledger"

    for claim in derived_claims:
        rel_path, sep, func_name = claim.evidence.partition("::")
        target = REPO_ROOT / rel_path
        assert target.is_file(), (
            f"Derived evidence path {target} missing for {claim.identifier}"
        )
        if sep:
            assert func_name, f"Empty function suffix in {claim.evidence!r}"
            assert rel_path.startswith("src/") and rel_path.endswith(".py")
            mod_name = (
                rel_path.removeprefix("src/").removesuffix(".py").replace("/", ".")
            )
            module = importlib.import_module(mod_name)
            assert hasattr(module, func_name), (
                f"Function {func_name!r} missing in {mod_name}"
            )


def test_verification_suites_emit_all_suite_claims(
    capsys: CaptureFixture[str],
) -> None:
    """Both verification scripts emit explicit status-tagged ledger lines."""
    verify_5d_sfed.main()
    out_5d = capsys.readouterr().out
    verify_11d_unification.main()
    out_11d = capsys.readouterr().out

    standalone_benchmarks = {
        "unif11d.t5.sota_5seed_experiment_arms",
        "unif11d.t5.fput10d_jvp_benchmark",
        "unif11d.t5.klein_gordon_10dof_benchmark",
    }
    for claim in CLAIMS:
        if claim.identifier.startswith("sfed5d."):
            assert claim.identifier in out_5d, (
                f"{claim.identifier} not emitted by verify_5d_sfed.py"
            )
            assert f"[{claim.status.upper()}] {claim.identifier}" in out_5d
        elif claim.identifier not in standalone_benchmarks:
            assert claim.identifier in out_11d, (
                f"{claim.identifier} not emitted by verify_11d_unification.py"
            )
            assert f"[{claim.status.upper()}] {claim.identifier}" in out_11d

    assert sum(len(claims_by_status(s)) for s in VALID_STATUSES) == len(CLAIMS)
