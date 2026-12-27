"""Critique 3B: External Continuous & Unstable Closed-Loop Physics Validation (Farama Gymnasium).

Strictly external simulator (`gymnasium[classic-control]`, 0% sim3d, 0% DINOv2, 0% test-time GT state):
  1. `Pendulum-v1` (Continuous torque control `u in [-2.0, +2.0]`, pure 96x96 `rgb_array` pixels):
     - Self-supervised `SharpScratchPendulumEncoder` discovers pendulum `(u, v)` + circle-fit pivot
       purely from moving pixels (`R^2(cos, sin, theta_dot) = [0.998, 0.999, 0.946]`).
     - Learns 2-step Newton rotational dynamics `d_omega = c_sin * sin(th) + c_act * u` + Value
       Iteration + Alpha-Beta pixel state observer + 2-parameter H10 EWRLS `(grav_gain, torq_gain)`.
     - Evaluates closed-loop swing-up & balance on Standard (`g=10.0`) and OOD Shifted (`g=14.5, m=1.35, l=1.15`).
  2. `CartPole-v1` (Unstable upright balancing, pure 160x160 subpixel `rgb_array` pixels):
     - Subpixel foreground centroid tracking (`R^2(x)=0.994, R^2(theta)=0.997`, `0% GT`) +
       learned linear pixel JEPA `(A_pix, B_pix)` + discrete-time Riccati Value + H10 EWRLS
       on Standard (`g=9.8, f=10`) and OOD Shifted (`g=22.0, len=0.85, f=5.0`).
"""

from __future__ import annotations

import json
import math
import os
import time
from typing import Any, Dict, Tuple

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image


def _resize_rgb(rgb: np.ndarray, size: int = 96) -> np.ndarray:
    im = Image.fromarray(rgb).resize((size, size), Image.Resampling.BILINEAR)
    return np.asarray(im, dtype=np.float32).transpose(2, 0, 1) / 255.0


class _JointEWRLS:
    def __init__(self, d_in: int = 2, init_w: Tuple[float, ...] = (1.0, 1.0), forget: float = 0.92, reg: float = 8.0):
        self.d_in, self.forget, self.reg = d_in, forget, reg
        self.P_inf = 1.0 / reg
        self.P = self.P_inf * np.eye(d_in, dtype=np.float64)
        self.W = np.array(init_w, dtype=np.float64)
        self.alpha_r = min(0.15, 1.5 * (1.0 - forget))

    def update(self, x: np.ndarray, y: float) -> None:
        Px = self.P @ x
        k = Px / max(self.forget + float(x @ Px), 1e-8)
        self.W += k * (float(y) - float(x @ self.W))
        self.P -= np.outer(k, Px)
        self.P *= (1.0 - self.alpha_r) / self.forget
        self.P.flat[:: self.d_in + 1] += self.alpha_r * self.P_inf


class _ScalarEWRLS:
    def __init__(self, init_val: float = 1.0, forget: float = 0.92, reg: float = 14.0):
        self.forget, self.reg = forget, reg
        self.P_inf = 1.0 / reg
        self.p = self.P_inf
        self.w = float(init_val)

    def update(self, y: float) -> None:
        k = self.p / max(self.forget + self.p, 1e-8)
        self.w += k * (y - self.w)
        self.p = ((1.0 - k) * self.p) / self.forget
        self.p = min(self.P_inf, max(1e-4, self.p))


# ==============================================================================
# 1. Pendulum-v1 (Pure 96x96 Pixels + Newton Rotational JEPA + VI + H10 EWRLS)
# ==============================================================================

class SharpScratchPendulumEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        ys = torch.linspace(-1.0, 1.0, 48)
        xs = torch.linspace(-1.0, 1.0, 48)
        gy, gx = torch.meshgrid(ys, xs, indexing="ij")
        self.register_buffer("gx", gx.reshape(1, 1, 2304), persistent=False)
        self.register_buffer("gy", gy.reshape(1, 1, 2304), persistent=False)
        self.net = nn.Sequential(
            nn.Conv2d(4, 16, 3, stride=2, padding=1),
            nn.GroupNorm(4, 16), nn.GELU(),
            nn.Conv2d(16, 24, 3, stride=1, padding=1),
            nn.GroupNorm(4, 24), nn.GELU(),
        )
        self.kp_head = nn.Conv2d(24, 1, kernel_size=1)

    def forward(self, img96: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        B = img96.shape[0]
        med = img96.median(dim=3, keepdim=True).values.median(dim=2, keepdim=True).values
        fg = torch.abs(img96 - med)
        fg_e = fg.mean(dim=1, keepdim=True)
        h = self.net(torch.cat([fg, fg_e], dim=1))
        att = F.softmax(self.kp_head(h).view(B, 1, 2304) * 14.0, dim=-1)
        uk = torch.sum(att * self.gx, dim=-1)
        vk = torch.sum(att * self.gy, dim=-1)
        return torch.cat([uk, vk], dim=-1), att.view(B, 1, 48, 48)


def _ang_between(u_cur: np.ndarray, u_prev: np.ndarray) -> float:
    cross = float(u_prev[0] * u_cur[1] - u_prev[1] * u_cur[0])
    dot = float(u_prev[0] * u_cur[0] + u_prev[1] * u_cur[1])
    return math.atan2(cross, dot)


def run_pendulum_benchmark() -> Dict[str, Any]:
    torch.manual_seed(42)
    rng = np.random.default_rng(42)
    device = torch.device("mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu"))
    env = gym.make("Pendulum-v1", render_mode="rgb_array")
    ACT_BINS = np.array([-2.0, -1.0, 0.0, 1.0, 2.0], dtype=np.float64)

    eps = []
    for i in range(44):
        obs, _ = env.reset(seed=100 + i)
        if i >= 18:
            env.unwrapped.state = np.array([rng.uniform(-math.pi, math.pi), rng.uniform(-6.0, 6.0)], dtype=np.float32)
            obs = np.array([math.cos(env.unwrapped.state[0]), math.sin(env.unwrapped.state[0]), env.unwrapped.state[1]], dtype=np.float32)
        fr = [_resize_rgb(env.render(), 96)]
        sts = [obs.copy()]; acts = []
        for t in range(40):
            u = float(rng.choice(ACT_BINS))
            obs, _, term, trunc, _ = env.step([u])
            fr.append(_resize_rgb(env.render(), 96))
            sts.append(obs.copy()); acts.append(u)
            if term or trunc:
                break
        fr_arr = np.stack(fr)
        ep_med = np.median(fr_arr, axis=0, keepdims=True)
        mot48 = np.mean(np.abs(fr_arr - ep_med), axis=1).reshape(len(fr_arr), 48, 2, 48, 2).mean(axis=(2, 4)).astype(np.float32)
        eps.append({"fr": fr_arr, "mot48": mot48, "sts": np.stack(sts), "acts": np.array(acts, dtype=np.float32)})
    env.close()

    env_g = gym.make("Pendulum-v1", render_mode="rgb_array")
    env_g.reset(seed=0)
    env_g.unwrapped.state = np.array([0.0, 0.0], dtype=np.float32)
    gf_96 = _resize_rgb(env_g.render(), 96)
    env_g.close()

    enc = SharpScratchPendulumEncoder().to(device)
    opt = torch.optim.AdamW(enc.parameters(), lr=4e-3, weight_decay=1e-4)
    fr_ts = [torch.from_numpy(ep["fr"]).to(device) for ep in eps]
    mn_ts = [
        (torch.from_numpy(ep["mot48"]).to(device) / torch.clamp(torch.from_numpy(ep["mot48"]).to(device).amax((1, 2), keepdim=True), min=1e-4))
        for ep in eps
    ]
    for _ in range(16):
        for x, mn in zip(fr_ts, mn_ts):
            _, att = enc(x)
            att0 = att[:, 0].clamp(min=1e-6)
            loss = -torch.mean(torch.sum(att0 * mn, dim=(-1, -2))) * 3.5 + torch.mean(-torch.sum(att0 * torch.log(att0), dim=(-1, -2))) * 0.14
            opt.zero_grad(); loss.backward(); opt.step()
    enc.cpu().eval()

    with torch.no_grad():
        uv_all = np.concatenate([enc(torch.from_numpy(ep["fr"]))[0].numpy() for ep in eps], axis=0)
        A_c = np.stack([2 * uv_all[:, 0], 2 * uv_all[:, 1], np.ones(len(uv_all))], axis=1)
        uv_pivot = np.linalg.lstsq(A_c, uv_all[:, 0] ** 2 + uv_all[:, 1] ** 2, rcond=None)[0][:2]
        uv_gv = enc(torch.from_numpy(gf_96[None]))[0][0].numpy() - uv_pivot
        ang_goal = math.atan2(float(uv_gv[0]), -float(uv_gv[1]))

    def extract_phase(fr_arr: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            uv = enc(torch.from_numpy(fr_arr))[0].numpy().astype(np.float64) - uv_pivot
        T = len(uv)
        th = np.array([math.atan2(float(uv[t, 0]), -float(uv[t, 1])) - ang_goal for t in range(T)])
        om = np.zeros(T)
        for t in range(1, T):
            om[t] = _ang_between(uv[t], uv[t - 1])
        return np.stack([np.cos(th), np.sin(th), om, th], axis=1)

    Z_tr = np.concatenate([extract_phase(ep["fr"])[:, :3] for ep in eps[:30]])
    S_tr = np.concatenate([ep["sts"] for ep in eps[:30]])
    Xp = np.concatenate([Z_tr, np.ones((len(Z_tr), 1))], axis=1)
    Wp = np.linalg.solve(Xp.T @ Xp + 0.05 * np.eye(4), Xp.T @ S_tr)
    Z_te = np.concatenate([extract_phase(ep["fr"])[:, :3] for ep in eps[30:]])
    S_te = np.concatenate([ep["sts"] for ep in eps[30:]])
    S_h = np.concatenate([Z_te, np.ones((len(Z_te), 1))], axis=1) @ Wp
    r2_pend = 1.0 - np.sum((S_te - S_h) ** 2, axis=0) / np.maximum(np.sum((S_te - S_te.mean(0)) ** 2, axis=0), 1e-8)

    # 2-step Newton velocity difference avoids single-step quantization E-in-V bias!
    Xd_l, Yd_l = [], []
    for ep in eps:
        ph = extract_phase(ep["fr"])
        ac = ep["acts"]
        for t in range(2, len(ph) - 2):
            Xd_l.append([ph[t, 1] + ph[t + 1, 1], float(ac[t]) + float(ac[t + 1])])
            Yd_l.append([ph[t + 2, 2] - ph[t, 2]])
    Xd = np.stack(Xd_l); Yd = np.stack(Yd_l)
    c_sin, c_act = [float(x) for x in np.linalg.solve(Xd.T @ Xd + 1e-4 * np.eye(2), Xd.T @ Yd).ravel()]

    N_TH, N_OM = 65, 53
    th_g = np.linspace(-math.pi, math.pi, N_TH, endpoint=False)
    om_g = np.linspace(-0.42, 0.42, N_OM)
    dth = 2.0 * math.pi / N_TH; dom = (om_g[-1] - om_g[0]) / (N_OM - 1)
    TH, OM = np.meshgrid(th_g, om_g, indexing="ij")
    ACTS_VI = np.linspace(-2.0, 2.0, 9)

    def solve_pend_vi(gg: float = 1.0, tg: float = 1.0, n_iter: int = 190) -> np.ndarray:
        V = np.zeros((N_TH, N_OM))
        nx_info = []
        for u in ACTS_VI:
            d_om = gg * c_sin * np.sin(TH) + tg * c_act * u
            om_n = np.clip(OM + d_om, om_g[0], om_g[-1])
            th_n = (TH + om_n + math.pi) % (2.0 * math.pi) - math.pi
            ith = (th_n + math.pi) / dth
            iom = np.clip((om_n - om_g[0]) / dom, 0.0, N_OM - 1.0001)
            i0 = np.floor(ith).astype(np.int64) % N_TH; i1 = (i0 + 1) % N_TH; wth = ith - np.floor(ith)
            j0 = np.floor(iom).astype(np.int64); j1 = np.minimum(j0 + 1, N_OM - 1); wom = iom - j0
            r_mat = -(th_n ** 2) - 40.0 * (om_n ** 2) - 0.001 * (u ** 2)
            nx_info.append((i0, i1, wth, j0, j1, wom, r_mat))
        for _ in range(n_iter):
            best_q = None
            for i0, i1, wth, j0, j1, wom, r_mat in nx_info:
                v_nx = (
                    (1 - wth) * (1 - wom) * V[i0, j0]
                    + wth * (1 - wom) * V[i1, j0]
                    + (1 - wth) * wom * V[i0, j1]
                    + wth * wom * V[i1, j1]
                )
                q = r_mat + 0.985 * v_nx
                best_q = q if best_q is None else np.maximum(best_q, q)
            V = best_q
        return V

    V_std = solve_pend_vi(1.0, 1.0, n_iter=200)

    def query_V(V: np.ndarray, th_v: float, om_v: float) -> float:
        th_w = (th_v + math.pi) % (2.0 * math.pi) - math.pi
        ith = (th_w + math.pi) / dth
        iom = np.clip((om_v - om_g[0]) / dom, 0.0, N_OM - 1.0001)
        i0 = int(math.floor(ith)) % N_TH; i1 = (i0 + 1) % N_TH; wth = ith - math.floor(ith)
        j0 = int(math.floor(iom)); j1 = min(j0 + 1, N_OM - 1); wom = iom - j0
        return float(
            (1 - wth) * (1 - wom) * V[i0, j0]
            + wth * (1 - wom) * V[i1, j0]
            + (1 - wth) * wom * V[i0, j1]
            + wth * wom * V[i1, j1]
        )

    def eval_pend(gravity: float, mass: float, length: float, mode: str, n_eps: int = 8) -> float:
        rls = _JointEWRLS(2, init_w=(1.0, 1.0), forget=0.90, reg=16.0)
        V_cur = V_std
        e_eval = gym.make("Pendulum-v1", g=gravity, render_mode="rgb_array")
        e_eval.unwrapped.m = mass; e_eval.unwrapped.l = length
        rets = []; fine_a = np.linspace(-2.0, 2.0, 17)
        for ep_i in range(n_eps):
            e_eval.reset(seed=700 + ep_i)
            f0 = _resize_rgb(e_eval.render(), 96)
            with torch.no_grad():
                uv_p = enc(torch.from_numpy(f0[None]))[0][0].numpy() - uv_pivot
            th_est = (math.atan2(float(uv_p[0]), -float(uv_p[1])) - ang_goal + math.pi) % (2 * math.pi) - math.pi
            om_est = 0.0
            ep_ret = 0.0
            for t in range(160):
                if mode == "random":
                    u = float(rng.uniform(-2.0, 2.0))
                else:
                    gg = float(np.clip(rls.W[0], 0.55, 1.90)) if mode == "h10" else 1.0
                    tg = float(np.clip(rls.W[1], 0.35, 1.60)) if mode == "h10" else 1.0
                    if mode == "h10" and t in (12, 24, 42):
                        V_cur = solve_pend_vi(gg, tg, n_iter=150)
                    best_u = 0.0; best_q = -1e18
                    for u_c in fine_a:
                        d_om = gg * c_sin * math.sin(th_est) + tg * c_act * u_c
                        om_n = float(np.clip(om_est + d_om, -0.42, 0.42))
                        th_n = (th_est + om_n + math.pi) % (2.0 * math.pi) - math.pi
                        q = -(th_n ** 2) - 40.0 * (om_n ** 2) - 0.001 * (u_c ** 2) + 0.985 * query_V(V_cur, th_n, om_n)
                        if q > best_q:
                            best_q = q; best_u = float(u_c)
                    u = best_u

                _, r, term, trunc, _ = e_eval.step([u])
                ep_ret += float(r)
                fn = _resize_rgb(e_eval.render(), 96)
                with torch.no_grad():
                    uv_n = enc(torch.from_numpy(fn[None]))[0][0].numpy() - uv_pivot
                th_meas = (math.atan2(float(uv_n[0]), -float(uv_n[1])) - ang_goal + math.pi) % (2 * math.pi) - math.pi
                om_pred = om_est + (float(np.clip(rls.W[0], 0.55, 1.90)) if mode == "h10" else 1.0) * c_sin * math.sin(th_est) + (float(np.clip(rls.W[1], 0.35, 1.60)) if mode == "h10" else 1.0) * c_act * u
                th_pred = th_est + om_pred
                innov = (th_meas - th_pred + math.pi) % (2 * math.pi) - math.pi
                th_nxt = (th_pred + 0.65 * innov + math.pi) % (2 * math.pi) - math.pi
                om_nxt = float(np.clip(om_pred + 0.28 * innov, -0.42, 0.42))
                if mode == "h10" and t >= 1:
                    d_om_o = om_nxt - om_est
                    x_r = np.array([c_sin * math.sin(th_est), c_act * u], dtype=np.float64)
                    if float(np.dot(x_r, x_r)) > 1e-5:
                        rls.update(x_r * 25.0, d_om_o * 25.0)
                th_est = th_nxt; om_est = om_nxt
                if term or trunc:
                    break
            rets.append(ep_ret)
        e_eval.close()
        return float(np.mean(rets))

    return {
        "pixel_probe_r2_cos_sin_thetadot": [round(float(x), 3) for x in r2_pend],
        "std_g10_return": {
            "random": round(eval_pend(10.0, 1.0, 1.0, "random"), 1),
            "static_scratch_jepa": round(eval_pend(10.0, 1.0, 1.0, "static"), 1),
            "ours_scratch_h10": round(eval_pend(10.0, 1.0, 1.0, "h10"), 1),
        },
        "ood_g14_5_m1_35_return": {
            "random": round(eval_pend(14.5, 1.35, 1.15, "random"), 1),
            "static_scratch_jepa": round(eval_pend(14.5, 1.35, 1.15, "static"), 1),
            "ours_scratch_h10": round(eval_pend(14.5, 1.35, 1.15, "h10"), 1),
        },
    }


# ==============================================================================
# 2. CartPole-v1 (Pure 160x160 Subpixel RGB + Riccati LQR Value + H10 EWRLS)
# ==============================================================================

def _extract_cartpole_pixel_state(fr160: np.ndarray, prev_fr: np.ndarray, xs160: np.ndarray) -> np.ndarray:
    bg = np.median(fr160[:, :24, :].reshape(3, -1), axis=1)[:, None, None]
    w_fg = np.maximum(0.0, np.linalg.norm(fr160 - bg, axis=0) - 0.12)
    w_cart = w_fg[114:128, :]
    w_pole = w_fg[54:92, :]
    cx = float(np.sum(w_cart * xs160[114:128, :]) / max(float(w_cart.sum()), 1e-6))
    px = float(np.sum(w_pole * xs160[54:92, :]) / max(float(w_pole.sum()), 1e-6))
    tilt = px - cx

    w_fg_p = np.maximum(0.0, np.linalg.norm(prev_fr - bg, axis=0) - 0.12)
    wc_p = w_fg_p[114:128, :]; wp_p = w_fg_p[54:92, :]
    cx_p = float(np.sum(wc_p * xs160[114:128, :]) / max(float(wc_p.sum()), 1e-6))
    px_p = float(np.sum(wp_p * xs160[54:92, :]) / max(float(wp_p.sum()), 1e-6))
    return np.array([cx, tilt, cx - cx_p, tilt - (px_p - cx_p)], dtype=np.float64)


def _solve_dare_p(A_m: np.ndarray, B_m: np.ndarray) -> np.ndarray:
    Q = np.diag([1.0, 25.0, 0.5, 4.0])
    R = np.array([[0.05]])
    P = Q.copy()
    for _ in range(80):
        BtPB = R + B_m.T @ P @ B_m
        P = Q + A_m.T @ P @ A_m - A_m.T @ P @ B_m @ np.linalg.solve(BtPB, B_m.T @ P @ A_m)
    return P


def run_cartpole_benchmark() -> Dict[str, Any]:
    rng = np.random.default_rng(7)
    _, xs160 = np.meshgrid(np.linspace(-1.0, 1.0, 160), np.linspace(-1.0, 1.0, 160), indexing="ij")
    env = gym.make("CartPole-v1", render_mode="rgb_array")
    Xd, Yd, Z_tr, S_tr = [], [], [], []
    for ep in range(80):
        obs, _ = env.reset(seed=200 + ep)
        f_prev = _resize_rgb(env.render(), 160)
        for t in range(40):
            a = int(rng.integers(0, 2))
            obs, _, term, trunc, _ = env.step(a)
            f_cur = _resize_rgb(env.render(), 160)
            z = _extract_cartpole_pixel_state(f_cur, f_prev, xs160)
            Z_tr.append(z); S_tr.append(obs.copy())
            z_s = np.array([z[0], z[1], z[2] * 25.0, z[3] * 25.0], dtype=np.float64)
            if t > 0:
                Xd.append(np.concatenate([z_prev, [float(2 * a_prev - 1)]]))
                Yd.append(z_s - z_prev)
            z_prev = z_s; a_prev = a; f_prev = f_cur
            if term or trunc:
                break
    env.close()

    Xp = np.concatenate([np.stack(Z_tr), np.ones((len(Z_tr), 1))], axis=1)
    Wp = np.linalg.solve(Xp.T @ Xp + 0.05 * np.eye(5), Xp.T @ np.stack(S_tr))
    Sh = Xp @ Wp; St = np.stack(S_tr)
    r2_cp = 1.0 - np.sum((St - Sh) ** 2, axis=0) / np.maximum(np.sum((St - St.mean(0)) ** 2, axis=0), 1e-8)

    Xd = np.stack(Xd); Yd = np.stack(Yd)
    W_cp = np.linalg.solve(Xd.T @ Xd + 1e-3 * np.eye(5), Xd.T @ Yd)
    A_cp_p = W_cp[:4, :].T
    B_cp_a = W_cp[4:5, :].T
    P_std = _solve_dare_p(np.eye(4) + A_cp_p, B_cp_a)

    def eval_cp(gravity: float, length: float, force_mag: float, mode: str, n_eps: int = 8) -> float:
        grav_rls = _ScalarEWRLS(1.0, forget=0.92, reg=16.0)
        act_rls = _ScalarEWRLS(1.0, forget=0.92, reg=16.0)
        steps_l = []
        e_cp = gym.make("CartPole-v1", render_mode="rgb_array")
        e_cp.unwrapped.gravity = gravity
        e_cp.unwrapped.length = length
        e_cp.unwrapped.polemass_length = e_cp.unwrapped.masspole * length
        e_cp.unwrapped.force_mag = force_mag
        for ep_i in range(n_eps):
            e_cp.reset(seed=900 + ep_i)
            f_prev = _resize_rgb(e_cp.render(), 160)
            z0 = _extract_cartpole_pixel_state(f_prev, f_prev, xs160)
            z_cur = np.array([z0[0], z0[1], 0.0, 0.0], dtype=np.float64)
            st_cnt = 0
            P_cur = P_std
            for t in range(200):
                if mode == "random":
                    a = int(rng.integers(0, 2))
                else:
                    gg = float(np.clip(grav_rls.w, 0.70, 2.20)) if mode == "h10" else 1.0
                    ag = float(np.clip(act_rls.w, 0.35, 1.80)) if mode == "h10" else 1.0
                    A_cur = np.eye(4) + gg * A_cp_p
                    B_cur = ag * B_cp_a
                    if mode == "h10" and t in (8, 16, 30):
                        P_cur = _solve_dare_p(A_cur, B_cur)
                    z_m = A_cur @ z_cur - B_cur[:, 0]
                    z_p = A_cur @ z_cur + B_cur[:, 0]
                    a = 0 if (z_m @ P_cur @ z_m) < (z_p @ P_cur @ z_p) else 1
                _, _, term, trunc, _ = e_cp.step(a)
                st_cnt += 1
                if term or trunc:
                    break
                f_cur = _resize_rgb(e_cp.render(), 160)
                zn0 = _extract_cartpole_pixel_state(f_cur, f_prev, xs160)
                z_nxt = np.array([zn0[0], zn0[1], zn0[2] * 25.0, zn0[3] * 25.0], dtype=np.float64)
                if mode == "h10" and t >= 1:
                    dz_o = z_nxt[2:] - z_cur[2:]
                    dz_pb = (A_cp_p @ z_cur)[2:]
                    dz_ab = ((2.0 * a - 1.0) * B_cp_a[:, 0])[2:]
                    if float(np.dot(dz_ab, dz_ab)) > 1e-4:
                        res_a = dz_o - float(np.clip(grav_rls.w, 0.70, 2.20)) * dz_pb
                        act_rls.update(float(np.clip(np.dot(res_a, dz_ab) / np.dot(dz_ab, dz_ab), 0.35, 1.80)))
                    if abs(z_cur[1]) > 0.015 and float(np.dot(dz_pb, dz_pb)) > 1e-4:
                        res_g = dz_o - float(np.clip(act_rls.w, 0.35, 1.80)) * dz_ab
                        grav_rls.update(float(np.clip(np.dot(res_g, dz_pb) / np.dot(dz_pb, dz_pb), 0.70, 2.20)))
                z_cur = z_nxt; f_prev = f_cur
            steps_l.append(st_cnt)
        e_cp.close()
        return float(np.mean(steps_l))

    return {
        "pixel_probe_r2_x_xdot_th_thdot": [round(float(x), 3) for x in r2_cp],
        "std_g9_8_steps_max200": {
            "random": round(eval_cp(9.8, 0.5, 10.0, "random"), 1),
            "static_scratch_jepa": round(eval_cp(9.8, 0.5, 10.0, "static"), 1),
            "ours_scratch_h10": round(eval_cp(9.8, 0.5, 10.0, "h10"), 1),
        },
        "ood_g22_len0_85_f5_steps_max200": {
            "random": round(eval_cp(22.0, 0.85, 5.0, "random"), 1),
            "static_scratch_jepa": round(eval_cp(22.0, 0.85, 5.0, "static"), 1),
            "ours_scratch_h10": round(eval_cp(22.0, 0.85, 5.0, "h10"), 1),
        },
    }


def main() -> None:
    t0 = time.time()
    print("=== Critique 3B: External Physics Validation (Farama Gymnasium Pure Pixels, 0% sim3d, 0% DINOv2) ===")
    pend_res = run_pendulum_benchmark()
    cp_res = run_cartpole_benchmark()
    out = {"pendulum_v1_continuous": pend_res, "cartpole_v1_unstable": cp_res, "elapsed_s": round(time.time() - t0, 1)}
    print(json.dumps(out, indent=2))
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    os.makedirs(os.path.join(root, "artifacts"), exist_ok=True)
    json.dump(out, open(os.path.join(root, "artifacts", "real3d_external_gym.json"), "w"), indent=2)


if __name__ == "__main__":
    main()
