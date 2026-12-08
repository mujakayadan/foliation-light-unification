"""Tests for the PyTorch neural world-model benchmark."""

from __future__ import annotations

from foliation_light_unification.neural_world_model import (
    PINN,
    BaselineMLP,
    SelfSupervisedWorldModel,
    SymplecticHNN,
    generate_dataset,
    train_and_evaluate,
)


def test_dataset_generation_shapes() -> None:
    """Verify train and OOD curved-brane trajectory dataset shapes."""
    batch = generate_dataset(n_traj=6, n_steps=20, r0_range=(4.0, 8.0), noise_std=1e-3)
    assert batch.r.shape == (6, 20)
    assert batch.r_dot.shape == (6, 20)
    assert batch.phi_dot.shape == (6, 20)
    assert batch.t_dot.shape == (6, 20)
    assert batch.e_true.shape == (6,)
    assert batch.l_true.shape == (6,)


def test_model_forward_passes() -> None:
    """Verify forward pass shapes for all four architectures."""
    batch = generate_dataset(n_traj=4, n_steps=10, r0_range=(2.2, 3.8))
    mlp = BaselineMLP()
    pinn = PINN()
    hnn = SymplecticHNN()
    sswm = SelfSupervisedWorldModel()

    pred_mlp = mlp(batch.r, batch.r_dot, batch.phi_dot, batch.t_dot)
    pred_pinn = pinn(batch.r, batch.r_dot, batch.phi_dot, batch.t_dot)
    rdd_hnn, pdd_hnn = hnn(batch.r, batch.r_dot, batch.phi_dot)
    rdd_sswm, pdd_sswm = sswm.predict_accel(
        batch.r, batch.r_dot, batch.phi_dot, batch.t_dot
    )

    assert pred_mlp.shape == (4, 10, 2)
    assert pred_pinn.shape == (4, 10, 2)
    assert rdd_hnn.shape == (4, 10) and pdd_hnn.shape == (4, 10)
    assert rdd_sswm.shape == (4, 10) and pdd_sswm.shape == (4, 10)
    assert sswm.gp_flow_jacobian(batch.r).shape == (4, 10)


def test_self_supervised_beats_baseline_on_ood_conservation() -> None:
    """Verify SelfSupervisedWorldModel beats BaselineMLP on OOD energy drift and recovers f(r)."""
    results = train_and_evaluate(noise_std=0.0, epochs=150, seed=7)
    sswm = results["SelfSupervisedWorldModel"]
    mlp = results["BaselineMLP"]

    assert sswm["energy_drift"] < mlp["energy_drift"]
    assert sswm["metric_mae"] < 0.05
    assert abs(sswm["p_ang"] - 2.0) < 0.05
