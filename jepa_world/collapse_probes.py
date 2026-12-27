"""Representation Collapse & Physical Grounding Diagnostics for JEPA Latents.

Verifies rigorously that self-supervised representations:
  1. Do NOT suffer full or partial dimensional collapse (Effective Rank, Min/Mean Dim Std,
     Mean Off-Diagonal Covariance, Pairwise Cosine Spread).
  2. Encode real physical properties (`ball_x`, `ball_y`, `ball_vx`, `arm_x`, `slosh_theta`)
     linearly from raw pixels despite ZERO ground-truth physics supervision during training!
"""

from __future__ import annotations

from typing import Dict

import numpy as np


def compute_collapse_metrics(Z: np.ndarray) -> Dict[str, float]:
    """Measure non-collapse geometry of latent matrix `Z` shape `(N, d)`."""
    Z = np.asarray(Z, dtype=np.float64)
    N, d = Z.shape
    Zc = Z - Z.mean(axis=0, keepdims=True)
    cov = (Zc.T @ Zc) / max(1, N - 1)
    eigvals = np.linalg.eigvalsh(cov)
    eigvals = np.maximum(eigvals, 0.0)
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

    # Random pairs cosine similarity check (mean << 0.99 confirms non-collapsed discrimination)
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


def linear_probe_r2(Z_tr: np.ndarray, Y_tr: np.ndarray, Z_te: np.ndarray, Y_te: np.ndarray, reg: float = 1e-2) -> Dict[str, float]:
    """Fit ridge linear probe `Z -> physical_state` on train split; report held-out R^2."""
    Xtr = np.concatenate([Z_tr, np.ones((len(Z_tr), 1))], axis=1)
    Xte = np.concatenate([Z_te, np.ones((len(Z_te), 1))], axis=1)
    A = Xtr.T @ Xtr + reg * np.eye(Xtr.shape[1])
    W = np.linalg.solve(A, Xtr.T @ Y_tr)
    Y_hat = Xte @ W
    ss_res = np.sum((Y_te - Y_hat) ** 2, axis=0)
    ss_tot = np.sum((Y_te - Y_te.mean(axis=0, keepdims=True)) ** 2, axis=0) + 1e-8
    r2 = 1.0 - ss_res / ss_tot
    return {f"dim_{i}_r2": round(float(r2[i]), 4) for i in range(Y_te.shape[1])}
