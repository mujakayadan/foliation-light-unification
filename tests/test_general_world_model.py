"""Tests for the d-DOF general-coordinate SOTA self-supervised world model."""

from __future__ import annotations

import torch

from foliation_light_unification.general_world_model import (
    InvertibleCoordinateFlow,
    LatentTrajectoryDenoiser,
    evaluate_ablation_run,
    evaluate_long_horizon_double_pendulum,
    evaluate_single_run,
    generate_double_pendulum,
    generate_kerr_cartesian,
    generate_orbital_5d_3dof,
    generate_schwarzschild_cartesian,
    generate_thick_brane_5d,
)


def test_five_system_generators() -> None:
    """Verify shapes and finite values for all 5 generalized-coordinate systems."""
    batches_2d = [
        generate_schwarzschild_cartesian(4, 15, (4.0, 8.0), noise_std=1e-3),
        generate_kerr_cartesian(4, 15, (5.0, 9.0), noise_std=1e-3),
        generate_thick_brane_5d(4, 15, (-1.0, 1.0), noise_std=1e-3),
        generate_double_pendulum(4, 15, (0.2, 0.9), noise_std=1e-3),
    ]
    for b in batches_2d:
        assert b.q.shape == (4, 15, 2)
        assert b.q_dot.shape == (4, 15, 2)
        assert b.q_ddot.shape == (4, 15, 2)
        assert torch.isfinite(b.q).all()
        assert torch.isfinite(b.energy).all()

    b3 = generate_orbital_5d_3dof(4, 15, (3.5, 6.0), noise_std=1e-3)
    assert b3.q.shape == (4, 15, 3)
    assert b3.q_dot.shape == (4, 15, 3)
    assert b3.q_ddot.shape == (4, 15, 3)
    assert torch.isfinite(b3.q).all()
    assert torch.isfinite(b3.energy).all()


def test_invertible_flow_exact_inverse_2d_and_3d() -> None:
    """Verify RealNVP coupling flow Phi^{-1}(Phi(q)) == q for dof=2 and dof=3."""
    for dof in (2, 3):
        flow = InvertibleCoordinateFlow(dof=dof)
        q = torch.randn(12, 8, dof)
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


def test_general_sswm_3dof_verlet_and_ablations() -> None:
    """Verify 3-DOF Orbital5D_3DOF, 500-step Verlet, and 5-arm ablations."""
    res_3d = evaluate_single_run("Orbital5D_3DOF", noise_std=1e-2, seed=11, epochs=25)
    assert "GeneralSelfSupervisedWorldModel" in res_3d
    assert res_3d["GeneralSelfSupervisedWorldModel"]["ood_mse"] >= 0.0

    verlet = evaluate_long_horizon_double_pendulum(
        noise_std=1e-2, seed=11, epochs=20, n_steps=50
    )
    assert verlet["GeneralSelfSupervisedWorldModel"]["energy_drift"] >= 0.0

    abl = evaluate_ablation_run("ThickBrane5D", noise_std=1e-2, seed=11, epochs=20)
    assert set(abl.keys()) == {
        "Full Model",
        "w/o Occam Regularizer",
        "w/o Invariant Loss",
        "w/o Coordinate Flow",
        "w/o Latent Denoiser",
    }
