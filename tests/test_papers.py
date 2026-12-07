"""Tests for Paper 1, Paper 2, and the self-supervised world-model discovery study."""

from foliation_light_unification import (
    verify_paper1,
    verify_paper2,
    world_model_discovery,
)


def test_paper1_verification_suites() -> None:
    """All Paper 1 verification suites pass."""
    verify_paper1.main()


def test_paper2_verification_suites() -> None:
    """All Paper 2 verification suites pass."""
    verify_paper2.main()


def test_self_supervised_discovery() -> None:
    """Self-supervised discovery runs without hardcoded PDEs."""
    res = world_model_discovery.run_discovery_demo()
    assert abs(res["p_ang"] - 2.0) < 1e-6
    assert abs(res["w1"] + 1.0) < 1e-4
    assert abs(res["w2"]) < 1e-3
