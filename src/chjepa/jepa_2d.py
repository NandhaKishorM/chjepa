"""Anti-Collapse End-to-End 2D Visual JEPA Models & Collapse Probes."""

from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvJEPAEncoder(nn.Module):
    """Motion- & spatial-aware pixel encoder mapping `(B, 6, 64, 64)` -> `(B, d_z)` Euclidean latent."""

    def __init__(self, in_ch: int = 6, d_z: int = 64):
        super().__init__()
        self.d_z = int(d_z)
        ys = torch.linspace(-1.0, 1.0, 64)
        xs = torch.linspace(-1.0, 1.0, 64)
        gy, gx = torch.meshgrid(ys, xs, indexing="ij")
        self.register_buffer("coord_grid", torch.stack([gx, gy], dim=0).unsqueeze(0), persistent=False)

        self.stem = nn.Sequential(
            nn.Conv2d(in_ch + 5, 32, kernel_size=3, stride=2, padding=1),
            nn.GroupNorm(4, 32),
            nn.GELU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.GroupNorm(8, 64),
            nn.GELU(),
        )
        self.conv_high = nn.Sequential(
            nn.Conv2d(64, 96, kernel_size=3, stride=2, padding=1),
            nn.GroupNorm(8, 96),
            nn.GELU(),
            nn.Conv2d(96, 48, kernel_size=1),
            nn.GroupNorm(8, 48),
            nn.GELU(),
        )
        self.diff_pool = nn.Sequential(
            nn.AdaptiveAvgPool2d((4, 4)),
            nn.Flatten(),
        )
        ys8 = torch.linspace(-1.0, 1.0, 8)
        xs8 = torch.linspace(-1.0, 1.0, 8)
        gy8, gx8 = torch.meshgrid(ys8, xs8, indexing="ij")
        self.register_buffer("kp_x", gx8.reshape(1, 1, 64), persistent=False)
        self.register_buffer("kp_y", gy8.reshape(1, 1, 64), persistent=False)

        self.proj = nn.Sequential(
            nn.Linear(48 * 64 + 48 * 2 + 64 * 16, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Linear(256, d_z),
        )
        self.bn = nn.BatchNorm1d(d_z, affine=False, momentum=0.05)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        diff = x[:, 3:6] - x[:, 0:3]
        grid = self.coord_grid.expand(x.shape[0], -1, -1, -1)
        f16 = self.stem(torch.cat([x, diff, grid], dim=1))
        h = self.conv_high(f16)
        B = h.shape[0]
        h_flat = h.view(B, 48, 64)
        attn = F.softmax(h_flat, dim=-1)
        ex = torch.sum(attn * self.kp_x, dim=-1)
        ey = torch.sum(attn * self.kp_y, dim=-1)
        feat = torch.cat([h.flatten(1), ex, ey, self.diff_pool(f16)], dim=-1)
        z_raw = self.proj(feat)
        if z_raw.shape[0] > 1 or not self.training:
            z_raw = self.bn(z_raw)
        return z_raw


class DeterministicPredictor(nn.Module):
    def __init__(self, d_z: int = 64, d_act: int = 4):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(d_z + d_act, 192),
            nn.LayerNorm(192),
            nn.GELU(),
            nn.Linear(192, 192),
            nn.LayerNorm(192),
            nn.GELU(),
            nn.Linear(192, d_z),
        )

    def forward(self, z: torch.Tensor, act_vec: torch.Tensor) -> torch.Tensor:
        delta = self.mlp(torch.cat([z, act_vec], dim=-1))
        return F.layer_norm(z + 0.45 * delta, (z.shape[-1],))


class MultimodalPredictor(nn.Module):
    def __init__(self, d_z: int = 64, d_act: int = 4, n_modes: int = 6):
        super().__init__()
        self.d_z = int(d_z)
        self.n_modes = int(n_modes)
        self.trunk = nn.Sequential(
            nn.Linear(d_z + d_act, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Linear(256, 256),
            nn.LayerNorm(256),
            nn.GELU(),
        )
        self.mode_deltas = nn.Linear(256, n_modes * d_z)
        self.mode_logits = nn.Linear(256, n_modes)

    def forward(self, z: torch.Tensor, act_vec: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.trunk(torch.cat([z, act_vec], dim=-1))
        deltas = self.mode_deltas(h).view(-1, self.n_modes, self.d_z)
        z_modes = F.layer_norm(z.unsqueeze(1) + 0.50 * deltas, (self.d_z,))
        probs = F.softmax(self.mode_logits(h), dim=-1)
        return z_modes, probs


class AuxiliaryOutcomeHeads(nn.Module):
    def __init__(self, d_z: int = 64, d_act: int = 4):
        super().__init__()
        self.hazard_net = nn.Sequential(
            nn.Linear(d_z + d_act, 128),
            nn.GELU(),
            nn.Linear(128, 1),
        )

    def forward(self, z: torch.Tensor, act_vec: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.hazard_net(torch.cat([z, act_vec], dim=-1))).squeeze(-1)


class ModelFreeVisualPolicy(nn.Module):
    def __init__(self, n_actions: int = 8, d_z: int = 64):
        super().__init__()
        self.enc = ConvJEPAEncoder(in_ch=6, d_z=d_z)
        self.head = nn.Sequential(
            nn.Linear(d_z * 2, 128),
            nn.GELU(),
            nn.Linear(128, n_actions),
        )

    def forward(self, obs: torch.Tensor, goal_obs: torch.Tensor) -> torch.Tensor:
        z = self.enc(obs)
        zg = self.enc(goal_obs)
        return self.head(torch.cat([z, zg], dim=-1))


def jepa_infonce_vicreg_loss(
    z_pred: torch.Tensor,
    z_target: torch.Tensor,
    z_online_curr: torch.Tensor,
    temp: float = 0.20,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    B, d = z_pred.shape
    zp_n = F.normalize(z_pred, dim=-1)
    zt_n = F.normalize(z_target, dim=-1)
    logits = (zp_n @ zt_n.T) / temp
    labels = torch.arange(B, device=z_pred.device)
    nce_loss = F.cross_entropy(logits, labels)
    mse_loss = F.mse_loss(z_pred, z_target)

    mu = z_online_curr.mean(dim=0, keepdim=True)
    zc = z_online_curr - mu
    cov = (zc.T @ zc) / max(1, B - 1)
    std = torch.sqrt(torch.clamp(torch.diag(cov), min=1e-5))
    var_loss = torch.mean(F.relu(1.0 - std))
    off_diag = cov - torch.diag(torch.diag(cov))
    cov_loss = torch.sum(off_diag ** 2) / float(d)

    total = 2.0 * nce_loss + 0.5 * mse_loss + 4.0 * var_loss + 2.0 * cov_loss
    return total, mse_loss, nce_loss


def vicreg_loss(z1: torch.Tensor, z2: torch.Tensor, sim_w: float = 1.0, var_w: float = 10.0, cov_w: float = 6.0):
    return jepa_infonce_vicreg_loss(z1, z2, z1)


def compute_collapse_metrics(Z: np.ndarray) -> Dict[str, float]:
    Z = np.asarray(Z, dtype=np.float64)
    N, d = Z.shape
    Zc = Z - Z.mean(axis=0, keepdims=True)
    cov = (Zc.T @ Zc) / max(1, N - 1)
    eigvals = np.maximum(np.linalg.eigvalsh(cov), 0.0)
    s_eig = eigvals.sum()
    if s_eig > 1e-12:
        p = eigvals / s_eig
        p_pos = p[p > 1e-12]
        eff_rank = float(np.exp(-np.sum(p_pos * np.log(p_pos))))
    else:
        eff_rank = 1.0

    std_per_dim = np.sqrt(np.maximum(np.diag(cov), 0.0))
    off_diag = cov - np.diag(np.diag(cov))
    off_rms = float(np.sqrt(np.mean(off_diag ** 2)))

    rng = np.random.default_rng(0)
    i1 = rng.integers(0, N, size=min(1000, N))
    i2 = rng.integers(0, N, size=min(1000, N))
    Zn = Z / np.clip(np.linalg.norm(Z, axis=1, keepdims=True), 1e-8, None)
    pair_cos = np.sum(Zn[i1] * Zn[i2], axis=1)

    return {
        "n_samples": int(N),
        "dim": int(d),
        "effective_rank": round(eff_rank, 2),
        "rank_utilization_pct": round(100.0 * eff_rank / d, 1),
        "mean_dim_std": round(float(std_per_dim.mean()), 5),
        "min_dim_std": round(float(std_per_dim.min()), 5),
        "off_diag_cov_rms": round(off_rms, 6),
        "random_pair_cos_mean": round(float(pair_cos.mean()), 4),
        "random_pair_cos_std": round(float(pair_cos.std()), 4),
        "collapsed": bool(eff_rank < 4.0 or float(pair_cos.mean()) > 0.94),
    }


representation_collapse_report = compute_collapse_metrics
