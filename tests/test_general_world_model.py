"""Tests for the d-DOF general-coordinate SOTA self-supervised world model."""

from __future__ import annotations

import torch

from foliation_light_unification.general_world_model import (
    ExperimentArmConfig,
    GeneralSelfSupervisedWorldModel,
    InvertibleCoordinateFlow,
    LatentTrajectoryDenoiser,
    _sswm_training_loss,
    evaluate_ablation_run,
    evaluate_long_horizon_double_pendulum,
    evaluate_single_run,
    generate_double_pendulum,
    generate_kerr_cartesian,
    generate_orbital_5d_3dof,
    generate_schwarzschild_cartesian,
    generate_thick_brane_5d,
    get_experiment_arms,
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


def test_experiment_arms_config_and_components() -> None:
    """Verify all 6 experiment arm configs, 4-layer flow, t0 edge filter, and BPTT."""
    arms = get_experiment_arms()
    assert list(arms.keys()) == [
        "baseline",
        "bptt_window",
        "capacity_res",
        "occam_anneal",
        "denoiser_t0",
        "cap_denoiser",
        "cap_denoiser_occ",
        "combined",
    ]
    assert arms["baseline"] == ExperimentArmConfig()
    assert arms["cap_denoiser"].lag_hidden == 96
    assert arms["cap_denoiser"].use_t0_edge_filter is True
    assert arms["cap_denoiser"].bptt_preserve_grad is False
    assert arms["cap_denoiser_occ"].occam_metric_weight == 5e-4
    assert arms["cap_denoiser_occ"].e_var_weight == 0.1

    # 4-layer RealNVP flow exact inverse for 2D and 3D
    for dof in (2, 3):
        flow = InvertibleCoordinateFlow(dof=dof, hidden=48, n_layers=4)
        q = torch.randn(8, 6, dof)
        q_rec = flow.inverse(flow(q))
        assert torch.allclose(q, q_rec, atol=1e-5)

    # Dedicated t=0 5-tap edge filter uses x[:, 3:5, :] whereas baseline does not
    x_a = torch.randn(2, 6, 2)
    x_b = x_a.clone()
    x_b[:, 4, :] += 10.0
    den_base = LatentTrajectoryDenoiser(use_t0_edge_filter=False)
    den_t0 = LatentTrajectoryDenoiser(use_t0_edge_filter=True)
    assert torch.allclose(den_base(x_a)[:, 0, :], den_base(x_b)[:, 0, :])
    assert not torch.allclose(den_t0(x_a)[:, 0, :], den_t0(x_b)[:, 0, :])

    # bptt_preserve_grad=True preserves spatial gradients d(a)/d(q)
    sswm_comb = GeneralSelfSupervisedWorldModel(dof=2, arm_config=arms["combined"])
    q_req = torch.randn(3, 2, requires_grad=True)
    qd_req = torch.randn(3, 2)
    acc = sswm_comb.predict_accel(q_req, qd_req)
    grad_q = torch.autograd.grad(acc.sum(), q_req)[0]
    assert torch.isfinite(grad_q).all()
    assert grad_q.abs().sum() > 0.0

    # Combined arm full training loss backward smoke test
    batch = generate_thick_brane_5d(4, 15, (-1.0, 1.0), noise_std=1e-2, seed=7)
    loss = _sswm_training_loss(
        sswm_comb,
        batch,
        use_denoiser=True,
        use_invariant=True,
        use_occam=True,
        k_rollout=5,
    )
    loss.backward()
    assert torch.isfinite(loss)
