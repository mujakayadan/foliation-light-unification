"""Tests for 5D-SFED, 11D unification, and self-supervised world-model discovery."""

from foliation_light_unification import (
    verify_5d_sfed,
    verify_11d_unification,
    world_model_discovery,
)


def test_5d_sfed_verification_suites() -> None:
    """All 5D-SFED verification suites pass."""
    verify_5d_sfed.main()


def test_11d_unification_verification_suites() -> None:
    """All 11D unification verification suites pass."""
    verify_11d_unification.main()


def test_self_supervised_discovery() -> None:
    """Self-supervised discovery runs without hardcoded PDEs."""
    res = world_model_discovery.run_discovery_demo()
    assert abs(res["p_ang"] - 2.0) < 1e-6
    assert abs(res["w1"] + 1.0) < 1e-4
    assert abs(res["w2"]) < 1e-3
