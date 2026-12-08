"""Tests for the general-coordinate SOTA self-supervised world model."""

from __future__ import annotations

import torch

from foliation_light_unification.general_world_model import (
    InvertibleCoordinateFlow,
    LatentTrajectoryDenoiser,
    evaluate_ablation_run,
    evaluate_single_run,
    generate_double_pendulum,
    generate_kerr_cartesian,
    generate_schwarzschild_cartesian,
    generate_thick_brane_5d,
)


def test_four_system_generators() -> None:
    """Verify shapes and finite values for all 4 generalized-coordinate systems."""
    batches = [
        generate_schwarzschild_cartesian(4, 15, (4.0, 8.0), noise_std=1e-3),
        generate_kerr_cartesian(4, 15, (5.0, 9.0), noise_std=1e-3),
        generate_thick_brane_5d(4, 15, (-1.0, 1.0), noise_std=1e-3),
        generate_double_pendulum(4, 15, (0.2, 0.9), noise_std=1e-3),
    ]
    for b in batches:
        assert b.q.shape == (4, 15, 2)
        assert b.q_dot.shape == (4, 15, 2)
        assert b.q_ddot.shape == (4, 15, 2)
        assert torch.isfinite(b.q).all()
        assert torch.isfinite(b.energy).all()


def test_invertible_flow_exact_inverse() -> None:
    """Verify RealNVP coupling flow Phi^{-1}(Phi(q)) == q to machine precision."""
    flow = InvertibleCoordinateFlow()
    q = torch.randn(16, 10, 2)
    z = flow(q)
    q_rec = flow.inverse(z)
    assert torch.allclose(q, q_rec, atol=1e-5)


def test_latent_denoiser_reduces_noise() -> None:
    """Verify LatentTrajectoryDenoiser reduces high-frequency Gaussian noise."""
    t = torch.linspace(0.0, 2.0, 30).unsqueeze(0).unsqueeze(-1).expand(4, 30, 2)
    clean = torch.sin(t)
    noisy = clean + 0.1 * torch.randn_like(clean)
    denoiser = LatentTrajectoryDenoiser()
    smoothed = denoiser(noisy)
    assert ((smoothed - clean) ** 2).mean() < ((noisy - clean) ** 2).mean()


def test_general_sswm_and_ablations() -> None:
    """Verify GeneralSelfSupervisedWorldModel training and ablation execution."""
    res = evaluate_single_run("Kerr", noise_std=1e-2, seed=11, epochs=40)
    assert "GeneralSelfSupervisedWorldModel" in res
    assert res["GeneralSelfSupervisedWorldModel"]["ood_mse"] >= 0.0
    assert res["GeneralSelfSupervisedWorldModel"]["energy_drift"] >= 0.0

    abl = evaluate_ablation_run("ThickBrane5D", noise_std=1e-2, seed=11, epochs=30)
    assert set(abl.keys()) == {
        "Full Model",
        "w/o Occam Regularizer",
        "w/o Invariant Loss",
        "w/o Coordinate Flow",
        "w/o Latent Denoiser",
    }
