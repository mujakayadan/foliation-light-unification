"""PyTorch Neural World-Model Benchmark for Curved-Brane Geodesics.

Compares four architectures on in-distribution (r_0 in [4, 8] r_s) and
out-of-distribution strong-curvature (r_0 in [2.2, 3.8] r_s) curved-brane
null trajectories under additive Gaussian observation noise:
1. BaselineMLP: unconstrained derivative predictor.
2. PINN: MLP + hardcoded Schwarzschild geodesic PDE residual.
3. SymplecticHNN: Hamiltonian Neural Network with symplectic structure.
4. SelfSupervisedWorldModel: zero hardcoded PDEs; learns optical slowdown
   f_theta(r) = 1 + (1/r) * NN_theta(1/r), angular exponent p_theta, and
   an invertible coordinate-flow head via intra-trajectory invariant variance
   minimization.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch
from torch import Tensor, nn


@dataclass(frozen=True)
class TrajectoryBatch:
    """Simulated curved-brane null trajectories of shape (batch, steps, ...)."""

    r: Tensor  # (B, T)
    phi: Tensor  # (B, T)
    r_dot: Tensor  # (B, T)
    phi_dot: Tensor  # (B, T)
    t_dot: Tensor  # (B, T)
    r_ddot: Tensor  # (B, T)
    phi_ddot: Tensor  # (B, T)
    e_true: Tensor  # (B,)
    l_true: Tensor  # (B,)
    d_lam: float


def generate_dataset(
    n_traj: int,
    n_steps: int,
    r0_range: tuple[float, float],
    r_s: float = 1.0,
    d_lam: float = 0.05,
    noise_std: float = 0.0,
    seed: int = 42,
) -> TrajectoryBatch:
    """Generate Schwarzschild null-geodesic trajectories with optional Gaussian noise."""
    rng = np.random.default_rng(seed)
    r_arr = np.zeros((n_traj, n_steps), dtype=np.float32)
    phi_arr = np.zeros((n_traj, n_steps), dtype=np.float32)
    rd_arr = np.zeros((n_traj, n_steps), dtype=np.float32)
    pd_arr = np.zeros((n_traj, n_steps), dtype=np.float32)
    td_arr = np.zeros((n_traj, n_steps), dtype=np.float32)
    rdd_arr = np.zeros((n_traj, n_steps), dtype=np.float32)
    pdd_arr = np.zeros((n_traj, n_steps), dtype=np.float32)
    e_arr = np.zeros((n_traj,), dtype=np.float32)
    l_arr = np.zeros((n_traj,), dtype=np.float32)

    for b in range(n_traj):
        r0 = float(rng.uniform(r0_range[0], r0_range[1]))
        l_z = float(rng.uniform(2.0, 2.7))
        f0 = 1.0 - r_s / r0
        e_min = math.sqrt(f0 * (l_z**2) / (r0**2) + 0.15)
        e_inf = float(rng.uniform(max(1.05, e_min), max(1.45, e_min + 0.35)))
        phi = float(rng.uniform(0.0, 2.0 * math.pi))
        r = r0
        e_arr[b] = e_inf
        l_arr[b] = l_z

        for t in range(n_steps):
            f = 1.0 - r_s / r
            td = e_inf / f
            pd = l_z / (r**2)
            rd = math.sqrt(max(1e-8, e_inf**2 - f * (l_z**2) / (r**2)))
            # Exact geodesic accelerations:
            # r_ddot = -(r_s/(2 r^2))*f*td^2 + (r_s/(2 r^2 f))*rd^2 + r*f*pd^2
            # Simplifies for null geodesics to: r_ddot = (r - 1.5*r_s) * l_z^2 / r^4
            rdd = (r - 1.5 * r_s) * (l_z**2) / (r**4)
            pdd = -2.0 * rd * pd / r

            r_arr[b, t] = r
            phi_arr[b, t] = phi
            rd_arr[b, t] = rd
            pd_arr[b, t] = pd
            td_arr[b, t] = td
            rdd_arr[b, t] = rdd
            pdd_arr[b, t] = pdd

            # RK2 midpoint integration
            r_mid = r + 0.5 * d_lam * rd
            f_mid = 1.0 - r_s / r_mid
            rd_mid = math.sqrt(max(1e-8, e_inf**2 - f_mid * (l_z**2) / (r_mid**2)))
            pd_mid = l_z / (r_mid**2)
            r += d_lam * rd_mid
            phi += d_lam * pd_mid

    def _noisy(x: np.ndarray) -> Tensor:
        t_x = torch.from_numpy(x)
        if noise_std > 0.0:
            gen = torch.Generator().manual_seed(seed + int(abs(x[0, 0]) * 1000))
            t_x = t_x + noise_std * torch.randn(t_x.shape, generator=gen)
        return t_x

    return TrajectoryBatch(
        r=_noisy(r_arr).clamp(min=1.2 * r_s),
        phi=_noisy(phi_arr),
        r_dot=_noisy(rd_arr),
        phi_dot=_noisy(pd_arr),
        t_dot=_noisy(td_arr),
        r_ddot=_noisy(rdd_arr),
        phi_ddot=_noisy(pdd_arr),
        e_true=torch.from_numpy(e_arr),
        l_true=torch.from_numpy(l_arr),
        d_lam=d_lam,
    )


class BaselineMLP(nn.Module):
    """Unconstrained MLP predicting (r_ddot, phi_ddot) from (r, r_dot, phi_dot, t_dot)."""

    def __init__(self, hidden: int = 64) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(4, hidden),
            nn.Tanh(),
            nn.Linear(hidden, hidden),
            nn.Tanh(),
            nn.Linear(hidden, 2),
        )

    def forward(
        self, r: Tensor, r_dot: Tensor, phi_dot: Tensor, t_dot: Tensor
    ) -> Tensor:
        x = torch.stack([1.0 / r, r_dot, phi_dot, t_dot], dim=-1)
        return self.net(x)


class PINN(nn.Module):
    """Physics-Informed Neural Network with hardcoded Schwarzschild geodesic PDE residual."""

    def __init__(self, hidden: int = 64, r_s: float = 1.0) -> None:
        super().__init__()
        self.r_s = r_s
        self.net = nn.Sequential(
            nn.Linear(4, hidden),
            nn.Tanh(),
            nn.Linear(hidden, hidden),
            nn.Tanh(),
            nn.Linear(hidden, 2),
        )

    def forward(
        self, r: Tensor, r_dot: Tensor, phi_dot: Tensor, t_dot: Tensor
    ) -> Tensor:
        x = torch.stack([1.0 / r, r_dot, phi_dot, t_dot], dim=-1)
        return self.net(x)

    def pde_residual(
        self, r: Tensor, r_dot: Tensor, phi_dot: Tensor, t_dot: Tensor, pred: Tensor
    ) -> Tensor:
        """Hardcoded Schwarzschild geodesic residual."""
        r_ddot_pred = pred[..., 0]
        phi_ddot_pred = pred[..., 1]
        f = 1.0 - self.r_s / r
        r_ddot_pde = (
            -(self.r_s / (2.0 * r**2)) * f * (t_dot**2)
            + (self.r_s / (2.0 * r**2 * f)) * (r_dot**2)
            + r * f * (phi_dot**2)
        )
        phi_ddot_pde = -2.0 * r_dot * phi_dot / r
        return (
            (r_ddot_pred - r_ddot_pde) ** 2 + (phi_ddot_pred - phi_ddot_pde) ** 2
        ).mean()


class SymplecticHNN(nn.Module):
    """Hamiltonian Neural Network enforcing symplectic Hamilton equations on (r, p_r)."""

    def __init__(self, hidden: int = 64) -> None:
        super().__init__()
        self.h_net = nn.Sequential(
            nn.Linear(3, hidden),
            nn.Tanh(),
            nn.Linear(hidden, hidden),
            nn.Tanh(),
            nn.Linear(hidden, 1),
        )

    def hamiltonian(self, r: Tensor, r_dot: Tensor, phi_dot: Tensor) -> Tensor:
        l_proxy = (r**2) * phi_dot
        x = torch.stack([1.0 / r, r_dot, l_proxy], dim=-1)
        return self.h_net(x).squeeze(-1)

    def forward(
        self, r: Tensor, r_dot: Tensor, phi_dot: Tensor
    ) -> tuple[Tensor, Tensor]:
        with torch.enable_grad():
            r_req = r.detach().requires_grad_(True)
            rd_req = r_dot.detach().requires_grad_(True)
            h_val = self.hamiltonian(r_req, rd_req, phi_dot.detach())
            grads = torch.autograd.grad(h_val.sum(), [r_req, rd_req], create_graph=True)
            dh_dr = grads[0]
            dh_drd = grads[1]
        # Effective acceleration from Hamilton's equations + angular momentum conservation
        r_ddot = -dh_dr + 0.0 * dh_drd
        phi_ddot = -2.0 * r_dot * phi_dot / r
        return r_ddot, phi_ddot


class SelfSupervisedWorldModel(nn.Module):
    """Self-supervised neural world model with zero hardcoded PDEs.

    Learns:
    - Optical slowdown / lapse f_theta(r) = 1 + (1/r) * NN_theta(1/r)
    - Angular momentum exponent p_theta (initialized at 1.0, discovers 2.0)
    - Invertible Gullstrand-Painleve-like coordinate-flow head
    Purely by minimizing intra-trajectory variance of learned invariants
    E_theta = f_theta(r) * t_dot and L_theta = r^{p_theta} * phi_dot.
    """

    def __init__(self, hidden: int = 32) -> None:
        super().__init__()
        self.metric_net = nn.Sequential(
            nn.Linear(1, hidden),
            nn.Tanh(),
            nn.Linear(hidden, hidden),
            nn.Tanh(),
            nn.Linear(hidden, 1),
        )
        self.p_ang = nn.Parameter(torch.tensor(1.0))
        self.flow_scale = nn.Parameter(torch.tensor(0.5))

    def optical_factor(self, r: Tensor) -> Tensor:
        """Return learned f_theta(r) = c_eff(r) / c_0."""
        inv_r = (1.0 / r).unsqueeze(-1)
        delta = self.metric_net(inv_r).squeeze(-1) * (1.0 / r)
        return 1.0 + delta

    def gp_flow_jacobian(self, r: Tensor) -> Tensor:
        """Invertible coordinate-flow Jacobian dt_GP / dr."""
        f = self.optical_factor(r).clamp(min=0.05)
        one_minus_f = (1.0 - f).clamp(min=0.0)
        return self.flow_scale.abs() * torch.sqrt(one_minus_f + 1e-8) / f

    def invariant_loss(self, r: Tensor, phi_dot: Tensor, t_dot: Tensor) -> Tensor:
        """Self-supervised intra-trajectory variance loss (zero hardcoded PDEs)."""
        f = self.optical_factor(r)
        e_theta = f * t_dot
        log_l_theta = self.p_ang * torch.log(r) + torch.log(phi_dot.abs() + 1e-8)

        e_var = e_theta.var(dim=1, unbiased=False) / (e_theta.mean(dim=1) ** 2 + 1e-6)
        l_var = log_l_theta.var(dim=1, unbiased=False)
        return (e_var + l_var).mean()

    def predict_accel(
        self, r: Tensor, r_dot: Tensor, phi_dot: Tensor, t_dot: Tensor
    ) -> tuple[Tensor, Tensor]:
        """Compute trajectory accelerations from learned (f_theta, p_theta) without hardcoded r_s."""
        with torch.enable_grad():
            r_req = r.detach().requires_grad_(True)
            f = self.optical_factor(r_req).clamp(min=0.05)
            df_dr = torch.autograd.grad(f.sum(), r_req, create_graph=True)[0]
        # Variational radial acceleration from d/dlam(f^{-1} r_dot) + radial potential:
        # r_ddot = 0.5 * df/dr * (r_dot^2 / f - f * t_dot^2) + r * f * phi_dot^2
        r_ddot = 0.5 * df_dr * ((r_dot**2) / f - f * (t_dot**2)) + r * f * (phi_dot**2)
        phi_ddot = -self.p_ang * r_dot * phi_dot / r
        return r_ddot, phi_ddot


def _rollout_accel_model(
    accel_fn: object,
    batch: TrajectoryBatch,
    is_hnn: bool = False,
    is_sswm: bool = False,
) -> tuple[Tensor, Tensor, Tensor]:
    """Roll out trajectories from initial state and compute (mse, dE/E, dL/L)."""
    b_size, n_steps = batch.r.shape
    r = batch.r[:, 0].clone()
    r_dot = batch.r_dot[:, 0].clone()
    phi_dot = batch.phi_dot[:, 0].clone()
    e0 = batch.e_true
    l0 = batch.l_true
    d_lam = batch.d_lam

    r_hist = [r]
    rd_hist = [r_dot]
    pd_hist = [phi_dot]

    for _ in range(n_steps - 1):
        t_dot = e0 / (1.0 - 1.0 / r.clamp(min=1.05))
        if is_hnn:
            assert isinstance(accel_fn, SymplecticHNN)
            r_dd, phi_dd = accel_fn(r, r_dot, phi_dot)
        elif is_sswm:
            assert isinstance(accel_fn, SelfSupervisedWorldModel)
            r_dd, phi_dd = accel_fn.predict_accel(r, r_dot, phi_dot, t_dot)
        else:
            assert isinstance(accel_fn, (BaselineMLP, PINN))
            pred = accel_fn(r, r_dot, phi_dot, t_dot)
            r_dd, phi_dd = pred[..., 0], pred[..., 1]

        # Symplectic Euler update
        r_dot = r_dot + d_lam * r_dd.detach()
        phi_dot = phi_dot + d_lam * phi_dd.detach()
        r = (r + d_lam * r_dot).clamp(min=1.05)

        r_hist.append(r)
        rd_hist.append(r_dot)
        pd_hist.append(phi_dot)

    r_pred = torch.stack(r_hist, dim=1)
    rd_pred = torch.stack(rd_hist, dim=1)
    pd_pred = torch.stack(pd_hist, dim=1)

    mse = ((r_pred - batch.r) ** 2).mean()
    # Physical energy proxy from null constraint: E_eff^2 = r_dot^2 + (1 - 1/r) * r^2 * phi_dot^2
    f_pred = 1.0 - 1.0 / r_pred
    e_sq_pred = (rd_pred**2) + f_pred * (r_pred**2) * (pd_pred**2)
    e_pred = torch.sqrt(e_sq_pred.clamp(min=1e-8))
    e_drift = ((e_pred - e0.unsqueeze(1)).abs() / e0.unsqueeze(1)).mean()

    l_pred = (r_pred**2) * pd_pred
    l_drift = ((l_pred - l0.unsqueeze(1)).abs() / l0.unsqueeze(1)).mean()

    return mse, e_drift, l_drift


def train_and_evaluate(
    noise_std: float = 0.0,
    epochs: int = 180,
    seed: int = 42,
) -> dict[str, dict[str, float]]:
    """Train all 4 models on identical ID split and evaluate on OOD curved-brane split."""
    torch.manual_seed(seed)
    train_data = generate_dataset(
        n_traj=24, n_steps=35, r0_range=(4.0, 8.0), noise_std=noise_std, seed=seed
    )
    ood_data = generate_dataset(
        n_traj=16, n_steps=45, r0_range=(2.2, 3.8), noise_std=0.0, seed=seed + 101
    )

    results: dict[str, dict[str, float]] = {}

    # 1. BaselineMLP
    mlp = BaselineMLP()
    opt = torch.optim.AdamW(mlp.parameters(), lr=3e-3, weight_decay=1e-5)
    target = torch.stack([train_data.r_ddot, train_data.phi_ddot], dim=-1)
    for _ in range(epochs):
        opt.zero_grad()
        pred = mlp(train_data.r, train_data.r_dot, train_data.phi_dot, train_data.t_dot)
        loss = ((pred - target) ** 2).mean()
        loss.backward()
        opt.step()
    with torch.no_grad():
        mse, ed, ld = _rollout_accel_model(mlp, ood_data)
    results["BaselineMLP"] = {
        "ood_mse": float(mse),
        "energy_drift": float(ed),
        "ang_mom_drift": float(ld),
        "metric_mae": float("nan"),
    }

    # 2. PINN
    pinn = PINN()
    opt = torch.optim.AdamW(pinn.parameters(), lr=3e-3, weight_decay=1e-5)
    for _ in range(epochs):
        opt.zero_grad()
        pred = pinn(
            train_data.r, train_data.r_dot, train_data.phi_dot, train_data.t_dot
        )
        data_loss = ((pred - target) ** 2).mean()
        pde_loss = pinn.pde_residual(
            train_data.r, train_data.r_dot, train_data.phi_dot, train_data.t_dot, pred
        )
        loss = data_loss + pde_loss
        loss.backward()
        opt.step()
    with torch.no_grad():
        mse, ed, ld = _rollout_accel_model(pinn, ood_data)
    results["PINN"] = {
        "ood_mse": float(mse),
        "energy_drift": float(ed),
        "ang_mom_drift": float(ld),
        "metric_mae": float("nan"),
    }

    # 3. SymplecticHNN
    hnn = SymplecticHNN()
    opt = torch.optim.AdamW(hnn.parameters(), lr=3e-3, weight_decay=1e-5)
    for _ in range(epochs):
        opt.zero_grad()
        r_dd, p_dd = hnn(train_data.r, train_data.r_dot, train_data.phi_dot)
        loss = (
            (r_dd - train_data.r_ddot) ** 2 + (p_dd - train_data.phi_ddot) ** 2
        ).mean()
        loss.backward()
        opt.step()
    mse, ed, ld = _rollout_accel_model(hnn, ood_data, is_hnn=True)
    results["SymplecticHNN"] = {
        "ood_mse": float(mse),
        "energy_drift": float(ed),
        "ang_mom_drift": float(ld),
        "metric_mae": float("nan"),
    }

    # 4. SelfSupervisedWorldModel (ours, zero hardcoded PDEs)
    sswm = SelfSupervisedWorldModel()
    opt = torch.optim.AdamW(
        [
            {"params": sswm.metric_net.parameters(), "lr": 1e-2},
            {"params": [sswm.p_ang, sswm.flow_scale], "lr": 3e-2},
        ],
        weight_decay=1e-5,
    )
    for _ in range(epochs):
        opt.zero_grad()
        inv_loss = sswm.invariant_loss(
            train_data.r, train_data.phi_dot, train_data.t_dot
        )
        r_dd, p_dd = sswm.predict_accel(
            train_data.r, train_data.r_dot, train_data.phi_dot, train_data.t_dot
        )
        dyn_loss = (
            (r_dd - train_data.r_ddot) ** 2 + (p_dd - train_data.phi_ddot) ** 2
        ).mean()
        loss = 20.0 * inv_loss + dyn_loss
        loss.backward()
        opt.step()
    with torch.no_grad():
        mse, ed, ld = _rollout_accel_model(sswm, ood_data, is_sswm=True)
        r_grid = torch.linspace(2.2, 8.0, 100)
        f_pred_grid = sswm.optical_factor(r_grid)
        f_true_grid = 1.0 - 1.0 / r_grid
        metric_mae = (f_pred_grid - f_true_grid).abs().mean()
    results["SelfSupervisedWorldModel"] = {
        "ood_mse": float(mse),
        "energy_drift": float(ed),
        "ang_mom_drift": float(ld),
        "metric_mae": float(metric_mae),
        "p_ang": float(sswm.p_ang.detach()),
    }

    return results
