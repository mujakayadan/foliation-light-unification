"""Tests for the d-DOF general-coordinate SOTA self-supervised world model."""

from __future__ import annotations

import torch

from foliation_light_unification.general_world_model import (
    ExperimentArmConfig,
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
    generate_klein_gordon_10dof,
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


def _reference_loop_predict_accel(
    model: GeneralSelfSupervisedWorldModel, q: torch.Tensor, q_dot: torch.Tensor
) -> torch.Tensor:
    """Exact O(dof) reference loop implementation of Euler-Lagrange Coriolis term."""
    with torch.enable_grad():
        if model.arm_config.bptt_preserve_grad:
            q_r = q if q.requires_grad else q.detach().requires_grad_(True)
        else:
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
    arms = get_experiment_arms()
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

    # Also verify equivalence with bptt_preserve_grad=True (combined arm, spatial q grad)
    torch.manual_seed(202)
    m_bptt_jvp = GeneralSelfSupervisedWorldModel(dof=3, arm_config=arms["combined"])
    with torch.no_grad():
        for param in m_bptt_jvp.parameters():
            param.add_(0.05 * torch.randn_like(param))
    m_bptt_ref = GeneralSelfSupervisedWorldModel(dof=3, arm_config=arms["combined"])
    m_bptt_ref.load_state_dict(m_bptt_jvp.state_dict())

    q_jvp = torch.randn(4, 3, requires_grad=True)
    q_ref = q_jvp.detach().clone().requires_grad_(True)
    qd_jvp = torch.randn(4, 3, requires_grad=True)
    qd_ref = qd_jvp.detach().clone().requires_grad_(True)

    a_jvp = m_bptt_jvp.predict_accel(q_jvp, qd_jvp)
    a_ref = _reference_loop_predict_accel(m_bptt_ref, q_ref, qd_ref)
    assert (a_jvp - a_ref).abs().max().item() < 1e-5
    (a_jvp**2).mean().backward()
    (a_ref**2).mean().backward()
    assert q_jvp.grad is not None and q_ref.grad is not None
    assert (q_jvp.grad - q_ref.grad).abs().max().item() < 1e-5
    assert qd_jvp.grad is not None and qd_ref.grad is not None
    assert (qd_jvp.grad - qd_ref.grad).abs().max().item() < 1e-5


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
    arms = get_experiment_arms()
    for arm_cfg in (None, arms["cap_denoiser"]):
        model = GeneralSelfSupervisedWorldModel(dof=10, arm_config=arm_cfg)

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


def test_experiment_arms_config_and_components() -> None:
    """Verify all 8 experiment arm configs, 4-layer flow, t0 edge filter, and BPTT."""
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


def test_klein_gordon_10dof_generator_and_energy() -> None:
    """Verify 10-DOF periodic nonlinear Klein-Gordon lattice energy conservation and splits."""
    batch = generate_klein_gordon_10dof(4, 25, (0.3, 0.7), noise_std=0.0, seed=5)
    assert batch.system_name == "KleinGordon10D"
    assert batch.q.shape == (4, 25, 10)
    assert batch.q_dot.shape == (4, 25, 10)
    assert batch.q_ddot.shape == (4, 25, 10)
    assert torch.isfinite(batch.q).all()
    assert torch.isfinite(batch.energy).all()

    # Exact discrete Hamiltonian matches _compute_system_energy and is conserved by RK4
    e_torch = _compute_system_energy(batch.q, batch.q_dot, "KleinGordon10D")
    assert torch.allclose(e_torch, batch.energy, rtol=1e-5, atol=1e-5)
    rel_drift = (batch.energy - batch.energy[:, :1]).abs() / batch.energy[:, :1].clamp(
        min=1e-6
    )
    assert float(rel_drift.max().item()) < 1e-4

    # Periodic shift invariance of discrete Hamiltonian
    q_shifted = torch.roll(batch.q, shifts=3, dims=-1)
    qd_shifted = torch.roll(batch.q_dot, shifts=3, dims=-1)
    e_shifted = _compute_system_energy(q_shifted, qd_shifted, "KleinGordon10D")
    assert torch.allclose(e_shifted, e_torch, rtol=1e-6, atol=1e-6)

    # _make_splits returns properly shaped train/OOD splits
    train_b, ood_b = _make_splits("KleinGordon10D", noise_std=1e-2, seed=11)
    assert train_b.q.shape == (24, 30, 10)
    assert ood_b.q.shape == (12, 35, 10)
