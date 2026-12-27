"""Universal High-Res 3D JEPA + Long-Horizon (H9/H10) World Model & Planner.

Built on frozen `facebook/dinov2-small` (224x224 spatial + motion features) +
Ex-BMDP SVD abstraction + Action-Conditioned Latent Dynamics + Kernel-CME
Multimodal Transitions + Absorbing Howard Policy Iteration + CVaR_0.22 +
H10 CUSUM/EWRLS Online Adaptation + Partial 3D Occlusion Belief Filter.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .sim3d import ARM_ACTIONS


def extract_dinov2_motion_feat(cls_curr: np.ndarray, patch_curr: np.ndarray, cls_prev: np.ndarray, patch_prev: np.ndarray) -> np.ndarray:
    """Build crisp 1152-d spatial+temporal 3D feature vector from consecutive DINOv2 frames."""
    # Pool 16x16 (256) patches into 4x4 spatial regions (16 x 384 -> slice 24 = 384)
    g_cur = patch_curr.reshape(4, 4, 4, 4, 384).mean(axis=(1, 3)).reshape(16, 384)
    g_prv = patch_prev.reshape(4, 4, 4, 4, 384).mean(axis=(1, 3)).reshape(16, 384)
    reg_cur = g_cur[:, :24].reshape(-1)        # 384-d spatial layout
    reg_del = (g_cur - g_prv)[:, :24].reshape(-1)  # 384-d spatial velocity!
    v = np.concatenate([cls_curr, reg_cur, reg_del]).astype(np.float64)
    return v


def extract_sequence_features(cls_seq: np.ndarray, patch_seq: np.ndarray) -> np.ndarray:
    T = len(cls_seq)
    out = []
    for t in range(T):
        tp = max(0, t - 1)
        out.append(extract_dinov2_motion_feat(cls_seq[t], patch_seq[t], cls_seq[tp], patch_seq[tp]))
    return np.stack(out, axis=0)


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
    def __init__(self, d_in: int, d_out: int, forget: float = 0.96, reg: float = 1.2):
        self.d_in, self.d_out, self.forget, self.reg = d_in, d_out, forget, reg
        self.P_inf = 1.0 / reg
        self.P = self.P_inf * np.eye(d_in, dtype=np.float64)
        self.W = np.zeros((d_in, d_out), dtype=np.float64)
        self.alpha_reset = min(0.20, 1.5 * (1.0 - forget))
        self.n_updates = 0

    def soft_reset(self, retain: float = 0.22) -> None:
        self.P *= retain
        self.P.flat[:: self.d_in + 1] += (1.0 - retain) * self.P_inf

    def predict(self, x: np.ndarray) -> Tuple[np.ndarray, float]:
        x = np.asarray(x, dtype=np.float64).ravel()
        return x @ self.W, max(0.0, float(x @ (self.P @ x)))

    def update(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=np.float64).ravel()
        y = np.asarray(y, dtype=np.float64).ravel()
        Px = self.P @ x
        k = Px / max(self.forget + float(x @ Px), 1e-8)
        err = y - (x @ self.W)
        self.W += np.outer(k, err)
        self.P -= np.outer(k, Px)
        self.P *= (1.0 - self.alpha_reset) / self.forget
        self.P.flat[:: self.d_in + 1] += self.alpha_reset * self.P_inf
        if self.n_updates % 32 == 0:
            self.P = 0.5 * (self.P + self.P.T)
        self.n_updates += 1
        return err


class Universal3DRampWorldModel:
    """DINOv2 + Kernel-CME + Multimodal Transition Model for 3D Ball & Ramp (Exp 1 & Exp 2)."""

    def __init__(self, d_sub: int = 32, m_proto: int = 160):
        self.d_sub = int(d_sub)
        self.m_proto = int(m_proto)
        self.mu_x: Optional[np.ndarray] = None
        self.U_basis: Optional[np.ndarray] = None
        self.A_det: Optional[np.ndarray] = None
        self.b_det: Optional[np.ndarray] = None
        self.centres: Optional[np.ndarray] = None
        self.s2: float = 0.5
        self.P_cme: Optional[np.ndarray] = None
        self.W_probe: Optional[np.ndarray] = None

    def fit(self, feat_seqs: List[np.ndarray], state_seqs: List[np.ndarray]) -> None:
        X = np.concatenate(feat_seqs, axis=0).astype(np.float64)
        self.mu_x = X.mean(axis=0)
        _, _, Vt = np.linalg.svd(X - self.mu_x[None, :], full_matrices=False)
        self.U_basis = Vt[: self.d_sub].T

        Z_t_list, Z_n_list, S_all = [], [], []
        for fs, ss in zip(feat_seqs, state_seqs):
            Z = (fs.astype(np.float64) - self.mu_x[None, :]) @ self.U_basis
            Z_t_list.append(Z[:-1]); Z_n_list.append(Z[1:])
            S_all.append(ss.astype(np.float64))
        Zt = np.concatenate(Z_t_list, axis=0)
        Zn = np.concatenate(Z_n_list, axis=0)
        Z_all = np.concatenate([(fs.astype(np.float64) - self.mu_x[None, :]) @ self.U_basis for fs in feat_seqs], axis=0)
        S_cat = np.concatenate(S_all, axis=0)

        # Linear latent predictor (1-step)
        Za = np.concatenate([Zt, np.ones((len(Zt), 1))], axis=1)
        W = np.linalg.solve(Za.T @ Za + 8.0 * np.eye(self.d_sub + 1), Za.T @ Zn)
        self.A_det = W[: self.d_sub, :].T
        self.b_det = W[self.d_sub, :]

        # Frozen evaluation linear readout `Z -> (bx, by, vx, vy)`
        Z_p = np.concatenate([Z_all, np.ones((len(Z_all), 1))], axis=1)
        self.W_probe = np.linalg.solve(Z_p.T @ Z_p + 2.0 * np.eye(self.d_sub + 1), Z_p.T @ S_cat)

        # Kernel-CME Prototypes & Multimodal Transition Matrix P_cme (captures branching Left/Right/Stop!)
        chosen = [0]
        md2 = np.sum((Zt - Zt[0][None, :]) ** 2, axis=1)
        while len(chosen) < self.m_proto and len(chosen) < len(Zt):
            nx = int(np.argmax(md2))
            chosen.append(nx)
            md2 = np.minimum(md2, np.sum((Zt - Zt[nx][None, :]) ** 2, axis=1))
        self.centres = Zt[chosen]
        d2m = np.sum((self.centres[:, None, :] - self.centres[None, :, :]) ** 2, axis=2)
        self.s2 = max(0.04, 0.045 * float(np.median(d2m[d2m > 1e-8])))

        N_cme = np.zeros((len(self.centres), len(self.centres)), dtype=np.float64)
        for z0, z1 in zip(Zt, Zn):
            N_cme += np.outer(self.kernel_belief(z0), self.kernel_belief(z1))
        self.P_cme = (N_cme + 1e-4 / len(self.centres)) / (N_cme.sum(axis=1, keepdims=True) + 1e-4)

    def encode_latent(self, feat: np.ndarray) -> np.ndarray:
        assert self.mu_x is not None and self.U_basis is not None
        return (feat.astype(np.float64) - self.mu_x) @ self.U_basis

    def decode_state(self, z: np.ndarray) -> np.ndarray:
        assert self.W_probe is not None
        if z.ndim == 1:
            return np.append(z, 1.0) @ self.W_probe
        return np.concatenate([z, np.ones((len(z), 1))], axis=1) @ self.W_probe

    def kernel_belief(self, z: np.ndarray, top_k: int = 5) -> np.ndarray:
        assert self.centres is not None
        d2 = np.sum((self.centres - z[None, :]) ** 2, axis=1)
        idx = np.argpartition(d2, top_k - 1)[:top_k]
        lg = -0.5 * d2[idx] / self.s2
        lg -= lg.max()
        w = np.zeros(len(self.centres), dtype=np.float64)
        v = np.exp(lg)
        w[idx] = v / v.sum()
        return w

    def rollout_deterministic(self, z0: np.ndarray, steps: int) -> np.ndarray:
        assert self.A_det is not None and self.b_det is not None
        z = z0.copy()
        out = [z.copy()]
        for _ in range(steps):
            z = self.A_det @ z + self.b_det
            out.append(z.copy())
        return np.stack(out, axis=0)

    def rollout_multimodal_cme(self, z0: np.ndarray, steps: int) -> Tuple[np.ndarray, np.ndarray]:
        """Propagate exact nonparametric Kernel-CME belief distribution `b_{t+1} = b_t @ P_cme`!

        Returns `(belief_dist_T [steps+1, M], decoded_states_per_proto [M, 4])` — ZERO mode-averaging!
        """
        assert self.P_cme is not None and self.centres is not None
        b = self.kernel_belief(z0)
        hist = [b.copy()]
        for _ in range(steps):
            b = b @ self.P_cme
            b /= max(b.sum(), 1e-12)
            hist.append(b.copy())
        proto_states = self.decode_state(self.centres)
        return np.stack(hist, axis=0), proto_states


class UniversalH9H10ArmPlanner:
    """Universal H9/H10 Planner over DINOv2-small 224x224 + OcclusionBeliefFilter for 3D Robotics."""

    def __init__(
        self,
        transitions: Sequence[Tuple[np.ndarray, int, np.ndarray, bool, bool]],
        d_sub: int = 32,
        m_proto: int = 200,
        top_k: int = 4,
        gamma: float = 0.94,
        c_cat: float = 28.0,
        cvar_tau: float = 0.22,
        cvar_eta: float = 0.28,
        enable_h10: bool = True,
        seed: int = 0,
    ):
        self.name = "DINOv2+H9+H10(Ours)" if enable_h10 else "DINOv2+H9(0-shot)"
        self.d_sub = int(d_sub)
        self.m_proto = int(m_proto)
        self.top_k = int(top_k)
        self.gamma = float(gamma)
        self.c_cat = float(c_cat)
        self.cvar_tau = float(cvar_tau)
        self.cvar_eta = float(cvar_eta)
        self.enable_h10 = bool(enable_h10)
        self.n_actions = len(ARM_ACTIONS)

        # Build Ex-BMDP controllable subspace from transitions
        X_t = np.stack([t[0] for t in transitions], axis=0).astype(np.float64)
        acts = np.array([t[1] for t in transitions], dtype=np.int64)
        X_n = np.stack([t[2] for t in transitions], axis=0).astype(np.float64)
        dones = np.array([t[3] for t in transitions], dtype=bool)
        cats = np.array([t[4] for t in transitions], dtype=bool)

        self.mu_x = X_t.mean(axis=0)
        Xc = X_t - self.mu_x[None, :]
        A_oh = np.zeros((len(transitions), self.n_actions))
        A_oh[np.arange(len(transitions)), acts] = 1.0
        Z_in = np.concatenate([Xc, A_oh, np.ones((len(transitions), 1))], axis=1)
        W_p = np.linalg.solve(Z_in.T @ Z_in + 8.0 * np.eye(Z_in.shape[1]), Z_in.T @ (X_n - self.mu_x[None, :]))
        Xn_h = Z_in @ W_p
        _, _, Vt_e = np.linalg.svd(Xn_h - Xn_h.mean(0, keepdims=True), full_matrices=False)
        _, _, Vt_x = np.linalg.svd(Xc, full_matrices=False)
        cols = [Vt_e[k] for k in range(min(self.d_sub // 2, Vt_e.shape[0]))] + [Vt_x[k] for k in range(min(self.d_sub, Vt_x.shape[0]))]
        Q, _ = np.linalg.qr(np.stack(cols, axis=1), mode="reduced")
        self.U_basis = Q[:, : self.d_sub]

        Z_t = Xc @ self.U_basis
        Z_n = (X_n - self.mu_x[None, :]) @ self.U_basis

        # Farthest-point prototypes seeded with catastrophe terminal transitions
        chosen = [int(i) for i in np.where(cats)[0][: max(6, self.m_proto // 6)]] or [0]
        md2 = np.min(np.sum((Z_t[:, None, :] - Z_t[chosen][None, :, :]) ** 2, axis=2), axis=1)
        while len(chosen) < self.m_proto and len(chosen) < len(Z_t):
            nx = int(np.argmax(md2))
            chosen.append(nx)
            md2 = np.minimum(md2, np.sum((Z_t - Z_t[nx][None, :]) ** 2, axis=1))
        self.centres = Z_t[chosen[: self.m_proto]].astype(np.float64)
        d2m = np.sum((self.centres[:, None, :] - self.centres[None, :, :]) ** 2, axis=2)
        pos_d2 = d2m[d2m > 1e-8]
        self.s2 = max(0.03, 0.04 * float(np.median(pos_d2))) if len(pos_d2) > 0 else 0.5

        # Online per-action EWRLS dynamics & hazard models (initialized on train transitions!)
        self.dyn_perm = [_OnlineEWRLS(self.d_sub + 1, self.d_sub, forget=0.998, reg=2.5) for _ in range(self.n_actions)]
        self.dyn_trans = [_OnlineEWRLS(self.d_sub + 1, self.d_sub, forget=0.94, reg=2.0) for _ in range(self.n_actions)]
        self.haz_trans = [_OnlineEWRLS(self.d_sub + 1, 1, forget=0.94, reg=0.8) for _ in range(self.n_actions)]

        self.W_perm = np.zeros((self.n_actions, self.m_proto))
        self.H_perm = np.zeros((self.n_actions, self.m_proto))
        self.N_perm = np.zeros((self.n_actions, self.m_proto, self.m_proto))

        for i in range(len(transitions)):
            a = int(acts[i])
            kz = self._k_bel(Z_t[i])
            self.W_perm[a] += kz
            if cats[i]:
                self.H_perm[a] += kz
            za = np.append(Z_t[i], 1.0)
            self.haz_trans[a].update(za, np.array([1.0 if cats[i] else 0.0]))
            if not dones[i]:
                self.N_perm[a] += np.outer(kz, self._k_bel(Z_n[i]))
                self.dyn_perm[a].update(za, Z_n[i])
                self.dyn_trans[a].update(za, Z_n[i])

        self.W_trans = self.W_perm.copy()
        self.H_trans = self.H_perm.copy()
        self.N_trans = self.N_perm.copy()
        self.P_perm, self.H_node_perm = self._normalize(self.N_perm, self.W_perm, self.H_perm)
        self.P_trans, self.H_node_trans = self._normalize(self.N_trans, self.W_trans, self.H_trans)

        self.R_goal = np.zeros(self.m_proto)
        self.V_perm = np.zeros(self.m_proto)
        self.V_trans = np.zeros(self.m_proto)
        self._z_goal: Optional[np.ndarray] = None

        # Partial 3D occlusion latent belief state (reset at each episode start!)
        self.z_belief: Optional[np.ndarray] = None
        self.ema_step_norm = 0.8
        self.ema_surp = 0.8
        self.cusum_stat = 0.0
        self.shift_cooldown = 0
        self.post_shift_steps = 9999
        self.shift_count = 0
        self._steps_since_solve = 0

    def _normalize(self, N, W, H):
        M = self.m_proto
        P = np.zeros_like(N)
        Hn = np.zeros_like(W)
        for a in range(self.n_actions):
            rs = N[a].sum(axis=1, keepdims=True)
            P[a] = (N[a] + 1e-4 / M) / (rs + 1e-4)
            Hn[a] = np.clip(H[a] / np.maximum(W[a], 1e-2), 0.0, 0.99)
        return P, Hn

    def _k_bel(self, z: np.ndarray) -> np.ndarray:
        d2 = np.sum((self.centres - z[None, :]) ** 2, axis=1)
        k = min(self.top_k, self.m_proto)
        idx = np.argpartition(d2, k - 1)[:k]
        lg = -0.5 * d2[idx] / self.s2
        lg -= lg.max()
        w = np.zeros(self.m_proto, dtype=np.float64)
        v = np.exp(lg)
        w[idx] = v / v.sum()
        return w

    def _solve_pi(self, P_norm, H_node) -> np.ndarray:
        M, A = self.m_proto, self.n_actions
        pi = np.zeros(M, dtype=np.int64)
        V = np.zeros(M, dtype=np.float64)
        I_M = np.eye(M)
        idx_M = np.arange(M)
        for _ in range(4):
            P_pi = P_norm[pi, idx_M, :]
            h_pi = H_node[pi, idx_M]
            surv = 1.0 - h_pi
            rhs = surv * self.R_goal - self.c_cat * h_pi
            V = np.linalg.solve(I_M - self.gamma * (surv[:, None] * P_pi), rhs)
            Q = np.zeros((M, A))
            for a in range(A):
                ha = H_node[a]; sa = 1.0 - ha
                Q[:, a] = sa * self.R_goal - self.c_cat * ha + self.gamma * sa * (P_norm[a] @ V)
            pn = np.argmax(Q, axis=1)
            if np.array_equal(pn, pi): break
            pi = pn
        for _ in range(6):
            Qr = np.zeros((M, A))
            order = np.argsort(V, kind="mergesort")
            Vs = V[order]
            for a in range(A):
                ha = H_node[a]; sa = 1.0 - ha
                mq = sa * self.R_goal - self.c_cat * ha + self.gamma * sa * (P_norm[a] @ V)
                ps = sa[:, None] * P_norm[a][:, order]
                tc = np.minimum(ha, self.cvar_tau)
                rem = np.maximum(0.0, self.cvar_tau - ha)[:, None]
                cp = np.cumsum(ps, axis=1)
                pp = np.concatenate([np.zeros((M, 1)), cp[:, :-1]], axis=1)
                tk = np.clip(rem - pp, 0.0, ps)
                outc = self.R_goal[:, None] + self.gamma * Vs[None, :]
                cq = (tc * (-self.c_cat) + np.sum(tk * outc, axis=1)) / self.cvar_tau
                Qr[:, a] = (1.0 - self.cvar_eta) * mq + self.cvar_eta * cq
            V = Qr.max(axis=1)
        return V

    def start_episode(self, feat0: np.ndarray, goal_feat: np.ndarray) -> None:
        self.z_belief = (feat0.astype(np.float64) - self.mu_x) @ self.U_basis
        self._z_goal = (goal_feat.astype(np.float64) - self.mu_x) @ self.U_basis
        d2 = np.sum((self.centres - self._z_goal[None, :]) ** 2, axis=1)
        d2_rel = d2 - float(d2.min())
        scale = max(0.4, float(np.percentile(d2_rel, 25)) * 0.50)
        self.R_goal = 5.0 * np.exp(-d2_rel / scale) + 0.05
        self.V_perm = self._solve_pi(self.P_perm, self.H_node_perm)
        self.V_trans = self._solve_pi(self.P_trans, self.H_node_trans)

    def update_visual_belief(self, feat_t: np.ndarray, prev_action: Optional[int], vis: float = 1.0) -> Tuple[np.ndarray, bool]:
        """Update object-permanent latent belief through partial 3D occlusion!"""
        z_obs = (feat_t.astype(np.float64) - self.mu_x) @ self.U_basis
        if self.z_belief is None or prev_action is None:
            self.z_belief = z_obs
            return z_obs, False
        za = np.append(self.z_belief, 1.0)
        dyn = self.dyn_trans[prev_action] if (self.enable_h10 and self.post_shift_steps < 600) else self.dyn_perm[prev_action]
        z_pr, _ = dyn.predict(za)
        jump = float(np.linalg.norm(z_obs - z_pr))
        occluded_flag = (vis < 0.40) or (jump > max(3.5, 3.0 * self.ema_step_norm))
        if occluded_flag:
            self.z_belief = z_pr  # Coast smoothly behind 3D occluder!
        else:
            self.ema_step_norm = 0.88 * self.ema_step_norm + 0.12 * max(0.1, jump)
            self.z_belief = 0.25 * z_pr + 0.75 * z_obs
        return self.z_belief, occluded_flag

    def act(self, feat_t: np.ndarray, prev_action: Optional[int] = None, vis: float = 1.0) -> int:
        assert self._z_goal is not None
        z0, _ = self.update_visual_belief(feat_t, prev_action, vis=vis)
        kz0 = self._k_bel(z0)
        za = np.append(z0, 1.0)
        d_cur = float(np.linalg.norm(z0 - self._z_goal))

        w_p = 0.20 if (self.enable_h10 and self.post_shift_steps < 600) else 0.55
        V_use = w_p * self.V_perm + (1.0 - w_p) * self.V_trans
        P_use = w_p * self.P_perm + (1.0 - w_p) * self.P_trans
        H_use = w_p * self.H_node_perm + (1.0 - w_p) * self.H_node_trans

        r0 = float(kz0 @ self.R_goal)
        scores = np.zeros(self.n_actions)
        for a in range(self.n_actions):
            dyn = self.dyn_trans[a] if self.enable_h10 else self.dyn_perm[a]
            z1_hat, _ = dyn.predict(za)
            p1 = 0.55 * (kz0 @ P_use[a]) + 0.45 * self._k_bel(z1_hat)
            p1 /= max(p1.sum(), 1e-12)

            h_cme = float(kz0 @ H_use[a])
            h_ew, _ = self.haz_trans[a].predict(za)
            p_raw = 0.55 * h_cme + (0.45 * float(h_ew[0]) if self.enable_h10 else 0.0)
            p_cat = 0.0 if p_raw < 0.16 else float(np.clip((p_raw - 0.14) / 0.86, 0.0, 0.99))

            d_nxt = float(np.linalg.norm(z1_hat - self._z_goal))
            r_step = r0 + 0.65 * (d_cur - d_nxt)
            surv = 1.0 - p_cat
            mq = surv * r_step - self.c_cat * p_cat + self.gamma * surv * float(p1 @ V_use)
            probs_m1 = np.concatenate([[p_cat], surv * p1])
            vals_m1 = np.concatenate([[-self.c_cat], r_step + self.gamma * V_use])
            cq = _exact_discrete_cvar(probs_m1, vals_m1, tau=self.cvar_tau)
            scores[a] = (1.0 - self.cvar_eta) * mq + self.cvar_eta * cq

        return int(np.argmax(scores))

    def observe(self, feat_t: np.ndarray, action: int, feat_next: np.ndarray, done: bool, catastrophe: bool) -> float:
        if not self.enable_h10:
            return 0.0
        z = (feat_t.astype(np.float64) - self.mu_x) @ self.U_basis
        zn = (feat_next.astype(np.float64) - self.mu_x) @ self.U_basis
        za = np.append(z, 1.0)

        zp, _ = self.dyn_trans[action].predict(za)
        hp, _ = self.haz_trans[action].predict(za)
        dyn_err = float(np.linalg.norm(zn - zp))
        h_err = abs((1.0 if catastrophe else 0.0) - float(np.clip(hp[0], 0.0, 1.0)))
        surp = dyn_err + 4.5 * h_err
        self.ema_surp = 0.94 * self.ema_surp + 0.06 * min(surp, 6.0)

        if self.shift_cooldown > 0:
            self.shift_cooldown -= 1
        elif surp > max(1.4, 2.3 * self.ema_surp):
            self.cusum_stat += surp - 1.4 * self.ema_surp
            if self.cusum_stat > 3.2:
                for a in range(self.n_actions):
                    self.dyn_trans[a].soft_reset(0.20)
                    self.haz_trans[a].soft_reset(0.20)
                self.W_trans *= 0.25; self.H_trans *= 0.25; self.N_trans *= 0.25
                self.cusum_stat = 0.0
                self.shift_cooldown = 45
                self.post_shift_steps = 0
                self.shift_count += 1
        else:
            self.cusum_stat = max(0.0, 0.85 * self.cusum_stat)
        self.post_shift_steps += 1

        self.dyn_trans[action].update(za, zn)
        self.haz_trans[action].update(za, np.array([1.0 if catastrophe else 0.0]))
        kz = self._k_bel(z)
        self.W_trans[action] = 0.96 * self.W_trans[action] + kz
        if catastrophe:
            self.H_trans[action] = 0.96 * self.H_trans[action] + 2.5 * kz
            self.W_trans[action] += 1.5 * kz
        if not done:
            self.N_trans[action] = 0.96 * self.N_trans[action] + np.outer(kz, self._k_bel(zn))

        self._steps_since_solve += 1
        if catastrophe or done or self._steps_since_solve >= 6:
            self.P_trans, self.H_node_trans = self._normalize(self.N_trans, self.W_trans, self.H_trans)
            if self._z_goal is not None:
                self.V_trans = self._solve_pi(self.P_trans, self.H_node_trans)
            self._steps_since_solve = 0
        return surp
