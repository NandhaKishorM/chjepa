"""Planners over Self-Supervised Visual JEPA World Models:
  1. `DetJEPACEMPlanner`: Standard deterministic JEPA + Cross-Entropy Method (CEM-MPC) rollouts.
  2. `CMEJEPALongHorizonPlanner` (Ours): Multimodal Stochastic JEPA + Ex-BMDP Kernel-CME +
     Absorbing Howard Policy Iteration + CVaR_0.22 + H10 CUSUM/EWRLS Online Adaptation.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from .physics_env import ARM_ACTIONS


def _act_vec(a_idx: int) -> np.ndarray:
    ax, ay = ARM_ACTIONS[int(a_idx)]
    return np.array([ax / 2.5, ay / 1.0, abs(ax) / 2.5, abs(ay) / 1.0], dtype=np.float32)


def _exact_discrete_cvar(probs: np.ndarray, values: np.ndarray, tau: float = 0.22) -> float:
    order = np.argsort(values, kind="mergesort")
    p_s = probs[order]
    v_s = values[order]
    rem = float(tau)
    acc = 0.0
    for p, v in zip(p_s, v_s):
        if rem <= 1e-12:
            break
        take = min(float(p), rem)
        acc += take * float(v)
        rem -= take
    return acc / max(float(tau), 1e-8)


class _OnlineEWRLS:
    """Gradient-free Exponential-Resetting Recursive Least Squares for H10 dynamics/hazard adaptation."""

    def __init__(self, d_in: int, d_out: int, forget: float = 0.975, reg: float = 0.35):
        self.d_in = int(d_in)
        self.d_out = int(d_out)
        self.forget = float(forget)
        self.reg = float(reg)
        self.P_inf = 1.0 / self.reg
        self.P = self.P_inf * np.eye(self.d_in, dtype=np.float64)
        self.W = np.zeros((self.d_in, self.d_out), dtype=np.float64)
        self.alpha_reset = min(0.22, 1.5 * (1.0 - self.forget))
        self.n_updates = 0

    def soft_reset(self, retain: float = 0.18) -> None:
        self.P *= retain
        self.P.flat[:: self.d_in + 1] += (1.0 - retain) * self.P_inf

    def predict(self, x: np.ndarray) -> Tuple[np.ndarray, float]:
        x = np.asarray(x, dtype=np.float64).ravel()
        return x @ self.W, max(0.0, float(x @ (self.P @ x)))

    def update(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=np.float64).ravel()
        y = np.asarray(y, dtype=np.float64).ravel()
        Px = self.P @ x
        denom = self.forget + float(x @ Px)
        k = Px / max(denom, 1e-8)
        err = y - (x @ self.W)
        self.W += np.outer(k, err)
        self.P -= np.outer(k, Px)
        self.P *= (1.0 - self.alpha_reset) / self.forget
        self.P.flat[:: self.d_in + 1] += self.alpha_reset * self.P_inf
        if self.n_updates % 32 == 0:
            self.P = 0.5 * (self.P + self.P.T)
        self.n_updates += 1
        return err


class DetJEPACEMPlanner:
    """Standard Deterministic JEPA + CEM-MPC Baseline (finite horizon H, no online H10 adaptation)."""

    def __init__(
        self,
        encoder,
        predictor,
        hazard_head,
        device: torch.device,
        horizon: int = 8,
        n_samples: int = 64,
        n_iters: int = 3,
        top_k: int = 12,
        haz_weight: float = 12.0,
        seed: int = 0,
    ):
        self.name = f"DetJEPA+CEM(H={horizon})"
        self.enc = encoder
        self.pred = predictor
        self.haz = hazard_head
        self.device = device
        self.H = int(horizon)
        self.K = int(n_samples)
        self.n_iters = int(n_iters)
        self.top_k = int(top_k)
        self.haz_weight = float(haz_weight)
        self.rng = np.random.default_rng(seed)
        self.n_actions = len(ARM_ACTIONS)
        self._z_goal: Optional[torch.Tensor] = None
        self._act_vecs = torch.tensor(np.stack([_act_vec(a) for a in range(self.n_actions)]), device=device)

    @torch.no_grad()
    def set_goal_obs(self, goal_obs: np.ndarray) -> None:
        xg = torch.from_numpy(goal_obs[None]).to(self.device)
        self._z_goal = self.enc(xg)  # (1, d_z)

    @torch.no_grad()
    def act(self, obs: np.ndarray, eval_mode: bool = True) -> int:
        assert self._z_goal is not None
        z0 = self.enc(torch.from_numpy(obs[None]).to(self.device))  # (1, d_z)
        probs = np.full((self.H, self.n_actions), 1.0 / self.n_actions, dtype=np.float64)

        best_act = 0
        for _ in range(self.n_iters):
            seqs = np.zeros((self.K, self.H), dtype=np.int64)
            for h in range(self.H):
                seqs[:, h] = self.rng.choice(self.n_actions, size=self.K, p=probs[h])

            z = z0.repeat(self.K, 1)
            cum_haz = torch.zeros(self.K, device=self.device)
            disc_goal = torch.zeros(self.K, device=self.device)
            for h in range(self.H):
                a_idx = torch.from_numpy(seqs[:, h]).to(self.device)
                av = self._act_vecs[a_idx]
                p_h = self.haz(z, av)
                cum_haz += (0.94 ** h) * p_h
                z = self.pred(z, av)
                sim = F.cosine_similarity(z, self._z_goal, dim=-1)
                disc_goal += (0.94 ** h) * sim

            scores = (disc_goal - self.haz_weight * cum_haz).cpu().numpy()
            elite = np.argsort(scores)[-self.top_k :]
            best_act = int(seqs[elite[-1], 0])

            # Update categorical CEM distribution
            new_p = np.full((self.H, self.n_actions), 0.04, dtype=np.float64)
            for h in range(self.H):
                for idx in elite:
                    new_p[h, seqs[idx, h]] += 1.0
                new_p[h] /= new_p[h].sum()
            probs = 0.4 * probs + 0.6 * new_p
        return best_act

    def observe(self, *args, **kwargs) -> float:
        return 0.0


class CMEJEPALongHorizonPlanner:
    """Our Architecture: Multimodal Stochastic Ex-BMDP Kernel-CME + Absorbing Howard PI + CVaR + H10 Adaptation."""

    def __init__(
        self,
        encoder,
        mm_predictor,
        hazard_head,
        device: torch.device,
        transitions: Sequence[Tuple[np.ndarray, int, np.ndarray, bool, bool]],
        d_sub: int = 32,
        m_proto: int = 220,
        top_k: int = 4,
        gamma: float = 0.94,
        c_cat: float = 28.0,
        cvar_tau: float = 0.22,
        cvar_eta: float = 0.30,
        enable_h10: bool = True,
        seed: int = 0,
    ):
        self.name = "CME-JEPA+H10" if enable_h10 else "CME-JEPA(H9)"
        self.enc = encoder
        self.pred = mm_predictor
        self.haz = hazard_head
        self.device = device
        self.d_sub = int(d_sub)
        self.m_proto = int(m_proto)
        self.top_k = int(top_k)
        self.gamma = float(gamma)
        self.c_cat = float(c_cat)
        self.cvar_tau = float(cvar_tau)
        self.cvar_eta = float(cvar_eta)
        self.enable_h10 = bool(enable_h10)
        self.rng = np.random.default_rng(seed)
        self.n_actions = len(ARM_ACTIONS)
        self._act_vecs = torch.tensor(np.stack([_act_vec(a) for a in range(self.n_actions)]), device=device)

        self.mu_z = np.zeros(encoder.d_z, dtype=np.float64)
        self.U_basis = np.eye(encoder.d_z, self.d_sub, dtype=np.float64)
        self.centres: Optional[np.ndarray] = None
        self.kernel_s2 = 0.30

        # Dual Kernel-CME banks (Permanent for retention + Transient for H10 plasticity)
        self.W_perm = np.zeros((self.n_actions, self.m_proto), dtype=np.float64)
        self.H_perm = np.zeros((self.n_actions, self.m_proto), dtype=np.float64)
        self.N_perm = np.zeros((self.n_actions, self.m_proto, self.m_proto), dtype=np.float64)
        self.W_trans = np.zeros((self.n_actions, self.m_proto), dtype=np.float64)
        self.H_trans = np.zeros((self.n_actions, self.m_proto), dtype=np.float64)
        self.N_trans = np.zeros((self.n_actions, self.m_proto, self.m_proto), dtype=np.float64)

        self.P_norm_perm = np.full((self.n_actions, self.m_proto, self.m_proto), 1.0 / self.m_proto)
        self.H_node_perm = np.zeros((self.n_actions, self.m_proto))
        self.P_norm_trans = np.full((self.n_actions, self.m_proto, self.m_proto), 1.0 / self.m_proto)
        self.H_node_trans = np.zeros((self.n_actions, self.m_proto))

        self.V_perm = np.zeros(self.m_proto)
        self.V_trans = np.zeros(self.m_proto)
        self.R_goal_node = np.zeros(self.m_proto)
        self._z_goal_full: Optional[np.ndarray] = None
        self._z_goal_sub: Optional[np.ndarray] = None

        # H10 online EWRLS residual dynamics + hazard calibrator + CUSUM surprise tracker
        self.res_dyn = [_OnlineEWRLS(self.d_sub + 1, self.d_sub, forget=0.96, reg=0.8) for _ in range(self.n_actions)]
        self.res_haz = [_OnlineEWRLS(self.d_sub + 1, 1, forget=0.95, reg=0.45) for _ in range(self.n_actions)]
        self.ema_surp = 0.14
        self.cusum_stat = 0.0
        self.shift_cooldown = 0
        self.post_shift_steps = 9999
        self.shift_count = 0
        self._steps_since_solve = 0

        self._build_exbmdp_cme(transitions)

    @torch.no_grad()
    def _encode_np(self, obs: np.ndarray) -> np.ndarray:
        z = self.enc(torch.from_numpy(obs[None]).to(self.device))
        return z[0].cpu().numpy().astype(np.float64)

    @torch.no_grad()
    def _encode_batch_np(self, arr: np.ndarray, bs: int = 128) -> np.ndarray:
        outs = []
        for s in range(0, len(arr), bs):
            t = torch.from_numpy(arr[s : s + bs]).to(self.device)
            outs.append(self.enc(t).cpu().numpy())
        return np.concatenate(outs, axis=0).astype(np.float64)

    def _project(self, z_full: np.ndarray) -> np.ndarray:
        zc = z_full - self.mu_z
        return (zc @ self.U_basis) * 1.0

    def _kernel_belief(self, z_sub: np.ndarray) -> np.ndarray:
        assert self.centres is not None
        d = self.centres - z_sub[None, :]
        dist2 = np.sum(d * d, axis=1)
        k = min(self.top_k, self.m_proto)
        idx = np.argpartition(dist2, k - 1)[:k]
        logits = -0.5 * dist2[idx] / self.kernel_s2
        logits -= logits.max()
        w = np.zeros(self.m_proto, dtype=np.float64)
        vals = np.exp(logits)
        w[idx] = vals / vals.sum()
        return w

    def _build_exbmdp_cme(self, transitions: Sequence[Tuple[np.ndarray, int, np.ndarray, bool, bool]]) -> None:
        """Build Ex-BMDP orthogonal controllable subspace + Kernel-CME prototypes from pixel transitions."""
        obs_t = np.stack([t[0] for t in transitions], axis=0)
        acts = np.array([t[1] for t in transitions], dtype=np.int64)
        obs_n = np.stack([t[2] for t in transitions], axis=0)
        dones = np.array([t[3] for t in transitions], dtype=bool)
        cats = np.array([t[4] for t in transitions], dtype=bool)

        Z_t = self._encode_batch_np(obs_t)
        Z_n = self._encode_batch_np(obs_n)
        self.mu_z = Z_t.mean(axis=0)
        Zc = Z_t - self.mu_z[None, :]

        # Ex-BMDP Endogenous Subspace: SVD of action-predictive next-latent states
        A_oh = np.zeros((len(transitions), self.n_actions), dtype=np.float64)
        A_oh[np.arange(len(transitions)), acts] = 1.0
        Z_in = np.concatenate([Zc, A_oh, np.ones((len(transitions), 1))], axis=1)
        W_pred = np.linalg.solve(Z_in.T @ Z_in + 4.0 * np.eye(Z_in.shape[1]), Z_in.T @ (Z_n - self.mu_z[None, :]))
        Zn_hat = Z_in @ W_pred
        _, _, Vt_endo = np.linalg.svd(Zn_hat - Zn_hat.mean(0, keepdims=True), full_matrices=False)
        _, _, Vt_z = np.linalg.svd(Zc, full_matrices=False)
        cols = [Vt_endo[k] for k in range(min(self.d_sub // 2, Vt_endo.shape[0]))] + [Vt_z[k] for k in range(min(self.d_sub, Vt_z.shape[0]))]
        Q, _ = np.linalg.qr(np.stack(cols, axis=1), mode="reduced")
        self.U_basis = Q[:, : self.d_sub]

        Z_sub = Zc @ self.U_basis
        # Farthest-point prototypes seeded with catastrophe states so tail risks get dedicated nodes
        chosen: List[int] = [int(i) for i in np.where(cats)[0][: max(4, self.m_proto // 6)]]
        if not chosen:
            chosen = [0]
        min_d2 = np.min(np.sum((Z_sub[:, None, :] - Z_sub[chosen][None, :, :]) ** 2, axis=2), axis=1)
        while len(chosen) < self.m_proto and len(chosen) < len(Z_sub):
            nxt = int(np.argmax(min_d2))
            chosen.append(nxt)
            d2n = np.sum((Z_sub - Z_sub[nxt][None, :]) ** 2, axis=1)
            min_d2 = np.minimum(min_d2, d2n)
        self.centres = Z_sub[chosen[: self.m_proto]].astype(np.float64)

        d2_mat = np.sum((self.centres[:, None, :] - self.centres[None, :, :]) ** 2, axis=2)
        pos_d2 = d2_mat[d2_mat > 1e-8]
        self.kernel_s2 = max(0.02, 0.045 * float(np.median(pos_d2))) if len(pos_d2) > 0 else 0.25

        # Populate Kernel-CME empirical transition & hazard tables
        for i in range(len(transitions)):
            a = int(acts[i])
            kz = self._kernel_belief(Z_sub[i])
            self.W_perm[a] += kz
            if cats[i]:
                self.H_perm[a] += kz
            if not dones[i]:
                zns = (Z_n[i] - self.mu_z) @ self.U_basis
                kzn = self._kernel_belief(zns)
                self.N_perm[a] += np.outer(kz, kzn)

        self.W_trans = self.W_perm.copy()
        self.H_trans = self.H_perm.copy()
        self.N_trans = self.N_perm.copy()
        self._normalize_bank(perm=True)
        self._normalize_bank(perm=False)

    def _normalize_bank(self, perm: bool = True) -> None:
        N = self.N_perm if perm else self.N_trans
        W = self.W_perm if perm else self.W_trans
        H = self.H_perm if perm else self.H_trans
        P_out = self.P_norm_perm if perm else self.P_norm_trans
        H_out = self.H_node_perm if perm else self.H_node_trans
        M = self.m_proto
        for a in range(self.n_actions):
            rs = N[a].sum(axis=1, keepdims=True)
            P_out[a] = (N[a] + 1e-4 / M) / (rs + 1e-4)
            H_out[a] = np.clip(H[a] / np.maximum(W[a], 1e-2), 0.0, 0.99)

    def _solve_bank_pi(self, perm: bool = True) -> None:
        P_norm = self.P_norm_perm if perm else self.P_norm_trans
        H_node = self.H_node_perm if perm else self.H_node_trans
        M, A = self.m_proto, self.n_actions
        pi = np.zeros(M, dtype=np.int64)
        V = np.zeros(M, dtype=np.float64)
        I_M = np.eye(M, dtype=np.float64)
        idx_M = np.arange(M)

        for _ in range(4):
            P_pi = P_norm[pi, idx_M, :]
            h_pi = H_node[pi, idx_M]
            surv = 1.0 - h_pi
            rhs = surv * self.R_goal_node - self.c_cat * h_pi
            V = np.linalg.solve(I_M - self.gamma * (surv[:, None] * P_pi), rhs)
            Q = np.zeros((M, A), dtype=np.float64)
            for a in range(A):
                ha = H_node[a]
                sa = 1.0 - ha
                Q[:, a] = sa * self.R_goal_node - self.c_cat * ha + self.gamma * sa * (P_norm[a] @ V)
            pi_new = np.argmax(Q, axis=1)
            if np.array_equal(pi_new, pi):
                break
            pi = pi_new

        for _ in range(6):
            Q_risk = np.zeros((M, A), dtype=np.float64)
            order = np.argsort(V, kind="mergesort")
            V_s = V[order]
            for a in range(A):
                ha = H_node[a]
                sa = 1.0 - ha
                mean_q = sa * self.R_goal_node - self.c_cat * ha + self.gamma * sa * (P_norm[a] @ V)
                probs_s = sa[:, None] * P_norm[a][:, order]
                take_cat = np.minimum(ha, self.cvar_tau)
                rem = np.maximum(0.0, self.cvar_tau - ha)[:, None]
                cum_p = np.cumsum(probs_s, axis=1)
                prev_p = np.concatenate([np.zeros((M, 1)), cum_p[:, :-1]], axis=1)
                take = np.clip(rem - prev_p, 0.0, probs_s)
                outcomes = self.R_goal_node[:, None] + self.gamma * V_s[None, :]
                cvar_q = (take_cat * (-self.c_cat) + np.sum(take * outcomes, axis=1)) / self.cvar_tau
                Q_risk[:, a] = (1.0 - self.cvar_eta) * mean_q + self.cvar_eta * cvar_q
            V = Q_risk.max(axis=1)

        if perm:
            self.V_perm = V
        else:
            self.V_trans = V

    def set_goal_obs(self, goal_obs: np.ndarray) -> None:
        """Zero-shot goal conditioning from ANY rendered goal image via Howard PI + CVaR solve."""
        assert self.centres is not None
        self._z_goal_full = self._encode_np(goal_obs)
        self._z_goal_sub = self._project(self._z_goal_full)
        d2_goal = np.sum((self.centres - self._z_goal_sub[None, :]) ** 2, axis=1)
        d2_rel = d2_goal - float(d2_goal.min())
        scale = max(0.35, float(np.percentile(d2_rel, 25)) * 0.55)
        # Strictly positive goal reward [0.05 .. 4.55] -> V_star > 0 everywhere, so -28.0 spill is NEVER rational!
        self.R_goal_node = 4.5 * np.exp(-d2_rel / scale) + 0.05
        self._solve_bank_pi(perm=True)
        self._solve_bank_pi(perm=False)

    @torch.no_grad()
    def act(self, obs: np.ndarray, eval_mode: bool = True) -> int:
        assert self._z_goal_full is not None and self._z_goal_sub is not None
        z_full = self._encode_np(obs)
        z_sub = self._project(z_full)
        kz0 = self._kernel_belief(z_sub)
        z_aug = np.append(z_sub, 1.0)
        d_curr = float(np.linalg.norm(z_sub - self._z_goal_sub))

        # Batch-query Multimodal JEPA predictor + hazard head for all A actions in 1 forward pass!
        zt = torch.from_numpy(z_full.astype(np.float32))[None].repeat(self.n_actions, 1).to(self.device)
        z_modes, m_probs = self.pred(zt, self._act_vecs)  # (A, K, d_z), (A, K)
        h_nn = self.haz(zt, self._act_vecs).cpu().numpy()  # (A,)

        z_modes_np = z_modes.cpu().numpy().astype(np.float64)
        m_probs_np = m_probs.cpu().numpy().astype(np.float64)

        w_p = 0.22 if (self.enable_h10 and self.post_shift_steps < 600) else 0.55
        V_use = w_p * self.V_perm + (1.0 - w_p) * self.V_trans
        P_use = w_p * self.P_norm_perm + (1.0 - w_p) * self.P_norm_trans
        H_use = w_p * self.H_node_perm + (1.0 - w_p) * self.H_node_trans

        r0 = float(kz0 @ self.R_goal_node)
        scores = np.zeros(self.n_actions, dtype=np.float64)

        for a in range(self.n_actions):
            dz_res, _ = self.res_dyn[a].predict(z_aug) if self.enable_h10 else (0.0, 0.0)
            p1_jepa = np.zeros(self.m_proto, dtype=np.float64)
            d_next_exp = 0.0
            for k in range(z_modes_np.shape[1]):
                zn_sub = self._project(z_modes_np[a, k]) + (dz_res if self.enable_h10 else 0.0)
                w_k = float(m_probs_np[a, k])
                p1_jepa += w_k * self._kernel_belief(zn_sub)
                d_next_exp += w_k * float(np.linalg.norm(zn_sub - self._z_goal_sub))

            p1_cme = kz0 @ P_use[a]
            p1 = 0.55 * p1_jepa + 0.45 * p1_cme
            p1 /= max(p1.sum(), 1e-12)

            # H9 Hazard Deadzone (iter9_clean_pi.py): suppress sub-0.16 benign noise without drowning delayed risk!
            h_cme = float(kz0 @ H_use[a])
            h_res_pred, _ = self.res_haz[a].predict(z_aug) if self.enable_h10 else (np.array([0.0]), 0.0)
            p_raw = 0.45 * float(h_nn[a]) + 0.35 * h_cme + (0.45 * float(h_res_pred[0]) if self.enable_h10 else 0.0)
            p_cat = 0.0 if p_raw < 0.16 else float(np.clip((p_raw - 0.14) / 0.86, 0.0, 0.99))

            # Mild latent progress term (0.35) lets Howard PI V_use + CVaR steer away from delayed slosh cliffs!
            r_step = r0 + 0.35 * (d_curr - d_next_exp)
            surv = 1.0 - p_cat
            mean_val = surv * r_step - self.c_cat * p_cat + self.gamma * surv * float(p1 @ V_use)
            probs_m1 = np.concatenate([[p_cat], surv * p1])
            vals_m1 = np.concatenate([[-self.c_cat], r_step + self.gamma * V_use])
            cvar_val = _exact_discrete_cvar(probs_m1, vals_m1, tau=self.cvar_tau)
            scores[a] = (1.0 - self.cvar_eta) * mean_val + self.cvar_eta * cvar_val

        return int(np.argmax(scores))

    @torch.no_grad()
    def observe(self, obs: np.ndarray, action: int, next_obs: np.ndarray, done: bool, catastrophe: bool) -> float:
        """Online gradient-free H10 adaptation (`CUSUM` + cooldown + `EWRLS` + `Kernel-CME` transient update)."""
        if not self.enable_h10:
            return 0.0
        z_full = self._encode_np(obs)
        zn_full = self._encode_np(next_obs)
        z_sub = self._project(z_full)
        zn_sub = self._project(zn_full)
        z_aug = np.append(z_sub, 1.0)

        zt = torch.from_numpy(z_full.astype(np.float32))[None].to(self.device)
        av = self._act_vecs[action : action + 1]
        z_modes, m_probs = self.pred(zt, av)
        z_exp = torch.sum(z_modes * m_probs.unsqueeze(-1), dim=1)[0].cpu().numpy().astype(np.float64)
        z_exp_sub = self._project(z_exp)
        h_nn = float(self.haz(zt, av)[0].item())

        dyn_err = float(np.linalg.norm(zn_sub - z_exp_sub))
        h_err = abs((1.0 if catastrophe else 0.0) - h_nn)
        surp = dyn_err + 5.0 * h_err
        self.ema_surp = 0.94 * self.ema_surp + 0.06 * min(surp, 5.0)
        if self.shift_cooldown > 0:
            self.shift_cooldown -= 1
        elif surp > max(1.15, 2.5 * self.ema_surp):
            self.cusum_stat += surp - 1.5 * self.ema_surp
            if self.cusum_stat > 3.0:
                for a in range(self.n_actions):
                    self.res_dyn[a].soft_reset(retain=0.18)
                    self.res_haz[a].soft_reset(retain=0.18)
                self.W_trans *= 0.25
                self.H_trans *= 0.25
                self.N_trans *= 0.25
                self.cusum_stat = 0.0
                self.shift_cooldown = 45
                self.post_shift_steps = 0
                self.shift_count += 1
        else:
            self.cusum_stat = max(0.0, 0.85 * self.cusum_stat)
        self.post_shift_steps += 1

        # Update H10 EWRLS residuals + transient Kernel-CME
        self.res_dyn[action].update(z_aug, zn_sub - z_exp_sub)
        self.res_haz[action].update(z_aug, np.array([(1.0 if catastrophe else 0.0) - h_nn]))

        kz = self._kernel_belief(z_sub)
        self.W_trans[action] = 0.96 * self.W_trans[action] + kz
        if catastrophe:
            # Amplify tail catastrophe evidence slightly so 1 OOD spill immediately protects future runs!
            self.H_trans[action] = 0.96 * self.H_trans[action] + 2.5 * kz
            self.W_trans[action] += 1.5 * kz
        if not done:
            kzn = self._kernel_belief(zn_sub)
            self.N_trans[action] = 0.96 * self.N_trans[action] + np.outer(kz, kzn)

        self._steps_since_solve += 1
        if catastrophe or done or self._steps_since_solve >= 6:
            self._normalize_bank(perm=False)
            self._solve_bank_pi(perm=False)
            self._steps_since_solve = 0
        return surp
