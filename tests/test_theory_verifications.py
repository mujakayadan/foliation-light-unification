"""Tests for 5D-SFED, 11D unification, and self-supervised world-model discovery."""

from pytest import CaptureFixture

from foliation_light_unification import (
    verify_5d_sfed,
    verify_11d_unification,
    world_model_discovery,
)


def test_5d_sfed_verification_suites(capsys: CaptureFixture[str]) -> None:
    """All 5D-SFED verification suites pass with explicit status tags."""
    verify_5d_sfed.main()
    out = capsys.readouterr().out
    assert "ALL 5D SFED CHECKS PASSED." in out
    assert "[FORMAL]" in out
    assert "[DERIVED]" in out
    assert "[ASSUMPTION]" in out
    assert "[OBSERVATIONAL]" in out
    assert "[CONJECTURE]" in out


def test_11d_unification_verification_suites(capsys: CaptureFixture[str]) -> None:
    """All 11D unification verification suites pass with explicit status tags."""
    verify_11d_unification.main()
    out = capsys.readouterr().out
    assert "ALL 11D UNIFICATION CHECKS PASSED." in out
    assert "[FORMAL]" in out
    assert "[DERIVED]" in out
    assert "[ASSUMPTION]" in out
    assert "[OBSERVATIONAL]" in out
    assert "[CONJECTURE]" in out


def test_self_supervised_discovery() -> None:
    """Self-supervised discovery runs without hardcoded PDEs."""
    res = world_model_discovery.run_discovery_demo()
    assert abs(res["p_ang"] - 2.0) < 1e-6
    assert abs(res["w1"] + 1.0) < 1e-4
    assert abs(res["w2"]) < 1e-3
