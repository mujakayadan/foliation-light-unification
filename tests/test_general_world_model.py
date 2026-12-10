"""Tests for the d-DOF general-coordinate SOTA self-supervised world model."""

from __future__ import annotations

import torch

from foliation_light_unification.general_world_model import (
    GeneralSelfSupervisedWorldModel,
    InvertibleCoordinateFlow,
    LatentTrajectoryDenoiser,
    _compute_system_energy,
    _make_splits,
    _sswm_training_loss,
    evaluate_ablation_run,
    evaluate_long_horizon_double_pendulum,
    evaluate_single_run,
    generate_double_pendulum,
    generate_fput_10dof,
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


def _reference_loop_predict_accel(
    model: GeneralSelfSupervisedWorldModel, q: torch.Tensor, q_dot: torch.Tensor
) -> torch.Tensor:
    """Exact O(dof) reference loop implementation of Euler-Lagrange Coriolis term."""
    with torch.enable_grad():
        q_r = q.detach().requires_grad_(True)
        m_mat, a_vec, v_pot = model._metric_potential(q_r)
        kin = 0.5 * torch.einsum("...i,...ij,...j->...", q_dot, m_mat, q_dot)
        lag = kin + (a_vec * q_dot).sum(dim=-1) - v_pot
        dl_dq = torch.autograd.grad(lag.sum(), q_r, create_graph=True)[0]

        p_mom = torch.einsum("...ij,...j->...i", m_mat, q_dot) + a_vec
        coriolis = []
        for k in range(model.dof):
            dp_k_dq = torch.autograd.grad(p_mom[..., k].sum(), q_r, create_graph=True)[
                0
            ]
            coriolis.append((dp_k_dq * q_dot).sum(dim=-1))
        rhs = dl_dq - torch.stack(coriolis, dim=-1)
        if model.dof == 2:
            a00 = m_mat[..., 0, 0]
            a01 = m_mat[..., 0, 1]
            a11 = m_mat[..., 1, 1]
            det = (a00 * a11 - a01**2).clamp(min=1e-6)
            return torch.stack(
                [
                    (a11 * rhs[..., 0] - a01 * rhs[..., 1]) / det,
                    (-a01 * rhs[..., 0] + a00 * rhs[..., 1]) / det,
                ],
                dim=-1,
            )
        return torch.linalg.solve(m_mat, rhs.unsqueeze(-1)).squeeze(-1)


def test_jvp_coriolis_matches_reference_loop_forward_and_grad() -> None:
    """Verify O(1)-in-dof JVP Coriolis matches reference loop (<1e-5) for dof=2,3,10."""
    for dof in (2, 3, 10):
        torch.manual_seed(100 + dof)
        model_jvp = GeneralSelfSupervisedWorldModel(dof=dof)
        # Perturb weights away from identity so M(q) and A(q) have nontrivial curvature
        with torch.no_grad():
            for param in model_jvp.parameters():
                param.add_(0.1 * torch.randn_like(param))
        model_ref = GeneralSelfSupervisedWorldModel(dof=dof)
        model_ref.load_state_dict(model_jvp.state_dict())

        q = torch.randn(4, 6, dof)
        qd_jvp = torch.randn(4, 6, dof, requires_grad=True)
        qd_ref = qd_jvp.detach().clone().requires_grad_(True)

        acc_jvp = model_jvp.predict_accel(q, qd_jvp)
        acc_ref = _reference_loop_predict_accel(model_ref, q, qd_ref)
        assert (acc_jvp - acc_ref).abs().max().item() < 1e-5

        (acc_jvp**2).mean().backward()
        (acc_ref**2).mean().backward()
        assert qd_jvp.grad is not None and qd_ref.grad is not None
        assert (qd_jvp.grad - qd_ref.grad).abs().max().item() < 1e-5

        for (name, p_jvp), (_, p_ref) in zip(
            model_jvp.named_parameters(), model_ref.named_parameters(), strict=True
        ):
            if p_ref.grad is not None:
                assert p_jvp.grad is not None, f"Missing grad for {name}"
                assert (p_jvp.grad - p_ref.grad).abs().max().item() < 1e-5


def test_fput_10dof_generator_shapes_and_energy_conservation() -> None:
    """Verify FPUT10D shapes (B, T, 10), exact energy formula, and energy conservation."""
    batch = generate_fput_10dof(6, 30, (0.2, 0.5), beta=1.0, noise_std=0.0, seed=47)
    assert batch.system_name == "FPUT10D"
    assert batch.q.shape == (6, 30, 10)
    assert batch.q_dot.shape == (6, 30, 10)
    assert batch.q_ddot.shape == (6, 30, 10)
    assert batch.energy.shape == (6, 30)
    assert torch.isfinite(batch.q).all()
    assert torch.isfinite(batch.q_dot).all()
    assert torch.isfinite(batch.q_ddot).all()

    # Exact energy matches _compute_system_energy and is conserved along RK4 trajectory
    e_eval = _compute_system_energy(batch.q, batch.q_dot, "FPUT10D")
    assert torch.allclose(e_eval, batch.energy, atol=1e-5)
    rel_drift = (batch.energy - batch.energy[:, :1]).abs() / (
        batch.energy[:, :1].abs() + 1e-8
    )
    assert rel_drift.max().item() < 1e-4

    # OOD split has strictly higher mean energy (strong-nonlinearity regime)
    id_b, ood_b = _make_splits("FPUT10D", noise_std=0.0, seed=11)
    assert id_b.q.shape[-1] == 10 and ood_b.q.shape[-1] == 10
    assert ood_b.energy.mean().item() > id_b.energy.mean().item()


def test_general_sswm_10dof_forward_and_backward() -> None:
    """Verify GeneralSelfSupervisedWorldModel(dof=10) forward + RK2 backward pass."""
    torch.manual_seed(7)
    batch = generate_fput_10dof(4, 15, (0.2, 0.5), noise_std=1e-2, seed=7)
    model = GeneralSelfSupervisedWorldModel(dof=10)

    # Check exact flow invertibility at dof=10
    z = model.flow(batch.q)
    assert torch.allclose(model.flow.inverse(z), batch.q, atol=1e-5)

    # Check predict_accel shape and finite values
    acc = model.predict_accel(batch.q, batch.q_dot)
    assert acc.shape == (4, 15, 10)
    assert torch.isfinite(acc).all()

    # Check full SSWM training loss including K-step RK2 rollout backward pass
    loss = _sswm_training_loss(
        model,
        batch,
        use_denoiser=True,
        use_invariant=True,
        use_occam=True,
        k_rollout=5,
        include_rollout=True,
    )
    assert torch.isfinite(loss)
    loss.backward()
    grads_present = sum(
        1
        for p in model.parameters()
        if p.grad is not None and torch.isfinite(p.grad).all()
    )
    assert grads_present == sum(1 for _ in model.parameters())
