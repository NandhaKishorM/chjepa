"""100% Self-Supervised Visual JEPA Training Pipeline (MPS / CPU).

Trains BOTH:
  1. `DetJEPA`: Standard Deterministic JEPA (Encoder + EMA Target + VICReg + DetPredictor + AuxHazard)
  2. `CME-JEPA`: Multimodal Stochastic Ex-BMDP JEPA (Encoder + EMA Target + VICReg +
     K-Mode Winner-Takes-All MultimodalPredictor + Self-Supervised Inverse Dynamics + AuxHazard)
  3. `ModelFreeVisualPolicy`: Direct pixel-to-action baseline trained on training demonstrations/rollouts.

Zero ground-truth physical coordinates (`bx, by, vx, theta`) are EVER accessed during training!
"""

from __future__ import annotations

import json
import os
import time
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .collapse_probes import compute_collapse_metrics, linear_probe_r2
from .models import (
    AuxiliaryOutcomeHeads,
    ConvJEPAEncoder,
    DeterministicPredictor,
    ModelFreeVisualPolicy,
    MultimodalPredictor,
    jepa_infonce_vicreg_loss,
)
from .physics_env import (
    ARM_ACTIONS,
    BallRampEnv,
    RampConfig,
    TableArmConfig,
    TableGlassArmEnv,
)


def _act_vec(a_idx: int) -> np.ndarray:
    ax, ay = ARM_ACTIONS[int(a_idx)]
    return np.array([ax / 2.5, ay / 1.0, abs(ax) / 2.5, abs(ay) / 1.0], dtype=np.float32)


def collect_training_data(seed: int = 42) -> Dict[str, Any]:
    """Collect pixel-only rollouts from TRAINING configurations (never seeing OOD Exp 4 configs!)."""
    rng = np.random.default_rng(seed)

    # 1. Ball & Ramp training episodes (domain-randomized colors so OOD physics generalizes without color shift!)
    ramp_seqs: List[Dict[str, Any]] = []
    for ep in range(85):
        angle = float(rng.uniform(16.0, 27.0))
        fric = float(rng.uniform(0.05, 0.12))
        has_obs = (ep % 2 == 1)
        obs_pos = (float(rng.uniform(0.56, 0.72)), float(rng.uniform(0.38, 0.62))) if has_obs else None
        jitter = 0.45 if has_obs else 0.0
        # Visual appearance randomization within training physics range
        b_col = (int(rng.integers(40, 235)), int(rng.integers(50, 200)), int(rng.integers(40, 180))) if ep % 3 == 0 else (218, 98, 56)
        t_col = (int(rng.integers(185, 230)), int(rng.integers(185, 230)), int(rng.integers(165, 235))) if ep % 3 == 0 else (214, 198, 172)
        cfg = RampConfig(
            ramp_angle_deg=angle,
            friction=fric,
            ball_color=b_col,
            table_color=t_col,
            obstacle_pos=obs_pos,
            obstacle_size=(0.045, 0.065),
            contact_jitter=jitter,
            restitution=0.72,
        )
        env = BallRampEnv(cfg, seed=seed + ep)
        obs = env.reset(bx=float(rng.uniform(0.10, 0.22)), by=float(rng.uniform(0.28, 0.72)))
        obss = [obs]
        states = [env.state_vector()]
        for _ in range(32):
            obs, _ = env.step()
            obss.append(obs)
            states.append(env.state_vector())
        ramp_seqs.append({"obs": np.stack(obss, axis=0), "states": np.stack(states, axis=0)})

    # 2. Robotic Arm + Standard Mug training episodes (diverse trajectories: smooth, medium, aggressive, steering)
    arm_seqs: List[Dict[str, Any]] = []
    arm_transitions: List[Tuple[np.ndarray, int, np.ndarray, bool, bool]] = []
    bc_pairs: List[Tuple[np.ndarray, np.ndarray, int]] = []  # (obs, goal_obs, safe_expert_act) for model-free baseline

    for ep in range(110):
        obs_list = []
        if ep % 3 == 1:
            obs_list = [(0.50, float(rng.uniform(0.42, 0.60)), 0.055)]
        elif ep % 3 == 2:
            obs_list = [(0.48, 0.40, 0.050), (0.64, 0.62, 0.050)]
        cfg = TableArmConfig(
            container_shape="standard_mug",
            spill_angle_rad=0.42,
            slosh_freq=4.2,
            slosh_damping=0.11,
            slosh_gain=5.2,
            friction_slip=1.0,
            obstacles=obs_list,
            goal_xy=(float(rng.uniform(0.76, 0.85)), float(rng.uniform(0.36, 0.66))),
        )
        env = TableGlassArmEnv(cfg, max_steps=36, seed=1000 + ep)
        obs = env.reset(start_xy=(float(rng.uniform(0.14, 0.24)), float(rng.uniform(0.32, 0.68))))
        g_obs = env.goal_obs()
        obss = [obs]
        states = [env.state_vector()]
        acts = []
        cats = []

        mode = ep % 4  # Mix exploratory, aggressive (so hazard sees spills!), smooth, and obstacle-avoiding!
        while not env.done:
            if mode == 0:
                a = int(rng.integers(0, len(ARM_ACTIONS)))
            elif mode == 1:
                a = int(rng.choice([1, 2, 3, 3]))  # explores fast acceleration & spills
            elif mode == 2:
                # Safe smooth controller for clean demonstrations (used only for BC baseline & safe trajectories)
                dx = cfg.goal_xy[0] - env.gx
                dy = cfg.goal_xy[1] - env.gy
                near_obs = any(0.0 < (ox - env.gx) < 0.16 and abs(env.gy - oy) < (orad + 0.08) for ox, oy, orad in cfg.obstacles)
                if abs(env.theta) > 0.22:
                    a = 4 if env.vx > 0.15 else 0
                elif near_obs:
                    oy_near = min(cfg.obstacles, key=lambda o: abs(o[0] - env.gx))[1]
                    a = 7 if env.gy < oy_near else 6
                elif dx < 0.10 and env.vx > 0.24:
                    a = 4
                elif abs(dy) > 0.08 and env.gx > 0.35:
                    a = 6 if dy > 0 else 7
                elif env.vx < 0.34:
                    a = 1
                else:
                    a = 0
                bc_pairs.append((obs, g_obs, a))
            else:
                a = int(rng.choice([0, 1, 1, 4, 6, 7]))

            nxt, _, done, cat, _ = env.step(a)
            arm_transitions.append((obs, a, nxt, done, cat))
            obss.append(nxt)
            states.append(env.state_vector())
            acts.append(a)
            cats.append(cat)
            obs = nxt

        arm_seqs.append({
            "obs": np.stack(obss, axis=0),
            "states": np.stack(states, axis=0),
            "acts": np.array(acts, dtype=np.int64),
            "cats": np.array(cats, dtype=bool),
        })

    # Flatten into `(obs_t, act_vec_t, obs_{t+1}, obs_{t+6}, cat_t, is_arm)` training tensors
    obs_t, obs_p1, obs_p6, act_v, cat_t, act_idx_arm, is_arm = [], [], [], [], [], [], []
    for sq in ramp_seqs:
        O = sq["obs"]
        T = len(O) - 1
        zero_a = np.zeros(4, dtype=np.float32)
        for t in range(T):
            obs_t.append(O[t])
            obs_p1.append(O[t + 1])
            obs_p6.append(O[min(T, t + 6)])
            act_v.append(zero_a)
            cat_t.append(0.0)
            act_idx_arm.append(-1)
            is_arm.append(0.0)

    for sq in arm_seqs:
        O, A, C = sq["obs"], sq["acts"], sq["cats"]
        T = len(A)
        # Compute discounted multi-step horizon hazard cue (still pixel-observable outcome only!)
        for t in range(T):
            obs_t.append(O[t])
            obs_p1.append(O[t + 1])
            obs_p6.append(O[min(T, t + 4)])
            act_v.append(_act_vec(int(A[t])))
            # Immediate spill OR spill within next 2 steps under fast momentum -> hazard affordance
            haz_horizon = 1.0 if any(C[t : min(T, t + 3)]) else 0.0
            cat_t.append(haz_horizon)
            act_idx_arm.append(int(A[t]))
            is_arm.append(1.0)

    return {
        "obs_t": np.stack(obs_t, axis=0),
        "obs_p1": np.stack(obs_p1, axis=0),
        "obs_p6": np.stack(obs_p6, axis=0),
        "act_v": np.stack(act_v, axis=0),
        "cat_t": np.array(cat_t, dtype=np.float32),
        "act_idx_arm": np.array(act_idx_arm, dtype=np.int64),
        "is_arm": np.array(is_arm, dtype=np.float32),
        "ramp_seqs": ramp_seqs,
        "arm_seqs": arm_seqs,
        "arm_transitions": arm_transitions,
        "bc_pairs": bc_pairs,
    }


@torch.no_grad()
def _ema_update(online: nn.Module, target: nn.Module, tau: float = 0.992) -> None:
    for po, pt in zip(online.parameters(), target.parameters()):
        pt.data.mul_(tau).add_(po.data, alpha=1.0 - tau)


def train_all_models(
    save_dir: str,
    epochs: int = 24,
    batch_size: int = 256,
    d_z: int = 64,
    seed: int = 42,
) -> Dict[str, Any]:
    os.makedirs(save_dir, exist_ok=True)
    torch.manual_seed(seed)
    np.random.seed(seed)
    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

    t0 = time.time()
    data = collect_training_data(seed=seed)
    N = len(data["obs_t"])
    print(f"Collected N={N} pixel transitions ({len(data['arm_transitions'])} arm, {len(data['bc_pairs'])} BC) in {time.time() - t0:.1f}s on {dev}")

    O_t = torch.from_numpy(data["obs_t"]).to(dev)
    O_1 = torch.from_numpy(data["obs_p1"]).to(dev)
    O_6 = torch.from_numpy(data["obs_p6"]).to(dev)
    A_v = torch.from_numpy(data["act_v"]).to(dev)
    C_t = torch.from_numpy(data["cat_t"]).to(dev)
    A_id = torch.from_numpy(data["act_idx_arm"]).to(dev)
    ramp_indices = np.where(data["is_arm"] < 0.5)[0]
    arm_indices = np.where(data["is_arm"] > 0.5)[0]

    # ------------------------------------------------------------------
    # 1. Train Baseline: Deterministic MSE-JEPA (DetJEPA)
    # ------------------------------------------------------------------
    det_enc = ConvJEPAEncoder(6, d_z=d_z).to(dev)
    det_tgt = ConvJEPAEncoder(6, d_z=d_z).to(dev)
    det_tgt.load_state_dict(det_enc.state_dict())
    det_pred = DeterministicPredictor(d_z=d_z, d_act=4).to(dev)
    det_haz = AuxiliaryOutcomeHeads(d_z=d_z, d_act=4).to(dev)
    det_inv = nn.Linear(d_z * 2, len(ARM_ACTIONS)).to(dev)
    opt_det = torch.optim.AdamW(
        list(det_enc.parameters()) + list(det_pred.parameters()) + list(det_haz.parameters()) + list(det_inv.parameters()),
        lr=1.5e-3,
        weight_decay=1e-4,
    )

    # ------------------------------------------------------------------
    # 2. Train Proposed: Multimodal Stochastic CME-JEPA
    # ------------------------------------------------------------------
    cme_enc = ConvJEPAEncoder(6, d_z=d_z).to(dev)
    cme_tgt = ConvJEPAEncoder(6, d_z=d_z).to(dev)
    cme_tgt.load_state_dict(cme_enc.state_dict())
    cme_pred = MultimodalPredictor(d_z=d_z, d_act=4, n_modes=6).to(dev)
    cme_haz = AuxiliaryOutcomeHeads(d_z=d_z, d_act=4).to(dev)
    cme_inv = nn.Linear(d_z * 2, len(ARM_ACTIONS)).to(dev)
    opt_cme = torch.optim.AdamW(
        list(cme_enc.parameters()) + list(cme_pred.parameters()) + list(cme_haz.parameters()) + list(cme_inv.parameters()),
        lr=1.5e-3,
        weight_decay=1e-4,
    )

    rng = np.random.default_rng(seed)
    t_tr = time.time()

    def _train_step_domain(idx_arr: np.ndarray, is_arm_batch: bool) -> None:
        idx = torch.from_numpy(idx_arr).to(dev)
        xb, x1, x6, ab, cb, aid = O_t[idx], O_1[idx], O_6[idx], A_v[idx], C_t[idx], A_id[idx]

        # --- DetJEPA step ---
        opt_det.zero_grad()
        zd0 = det_enc(xb)
        zd1 = det_enc(x1)
        with torch.no_grad():
            zd1_t = det_tgt(x1)
            zd6_t = det_tgt(x6)
        zd1_p = det_pred(zd0, ab)
        zd_roll = zd1_p
        for _ in range(3 if is_arm_batch else 5):
            zd_roll = det_pred(zd_roll, ab)
        l_jepa_d, _, _ = jepa_infonce_vicreg_loss(zd1_p, zd1_t, zd0, temp=0.20)
        l_ms_d = F.cross_entropy((F.normalize(zd_roll, dim=-1) @ F.normalize(zd6_t, dim=-1).T) / 0.20, torch.arange(len(idx), device=dev))
        l_inv_d = F.cross_entropy(det_inv(torch.cat([zd0, zd1], dim=-1)), aid) if is_arm_batch else 0.0
        pos_w = cb * 4.0 + 1.0
        p_hd = det_haz(zd0, ab)
        l_haz_d = torch.mean(pos_w * F.binary_cross_entropy(torch.clamp(p_hd, 1e-4, 1 - 1e-4), cb, reduction="none"))
        (l_jepa_d + 0.65 * l_ms_d + 0.65 * l_inv_d + (0.45 * l_haz_d if is_arm_batch else 0.0)).backward()
        opt_det.step()
        _ema_update(det_enc, det_tgt, tau=0.985)

        # --- CME-JEPA step ---
        opt_cme.zero_grad()
        zc0 = cme_enc(xb)
        zc1 = cme_enc(x1)
        with torch.no_grad():
            zc1_t = cme_tgt(x1)
            zc6_t = cme_tgt(x6)
        z_modes, m_probs = cme_pred(zc0, ab)  # (B, K, d_z), (B, K)
        d2_modes = torch.sum((z_modes - zc1_t.unsqueeze(1)) ** 2, dim=-1)
        best_k = torch.argmin(d2_modes, dim=1)
        z_best = z_modes[torch.arange(len(idx), device=dev), best_k]

        l_jepa_c, _, _ = jepa_infonce_vicreg_loss(z_best, zc1_t, zc0, temp=0.20)
        l_wta_min = 0.08 * d2_modes.gather(1, best_k.unsqueeze(1)).mean()
        l_pi = F.cross_entropy(torch.log(torch.clamp(m_probs, 1e-5, 1.0)), best_k.detach())
        p_marg = m_probs.mean(dim=0)
        l_mode_bal = torch.sum(p_marg * torch.log(torch.clamp(p_marg, 1e-5, 1.0)))

        # Unroll K-mode Winner-Takes-All across 4-6 steps so obstacle Left/Right/Stop branches specialize cleanly!
        zk = z_modes  # (B, K, d_z)
        K_m = zk.shape[1]
        ab_k = ab.unsqueeze(1).repeat(1, K_m, 1).view(-1, 4)
        n_roll = 3 if is_arm_batch else 5
        for _ in range(n_roll):
            z_flat = zk.view(-1, d_z)
            zm_next, mp_next = cme_pred(z_flat, ab_k)
            bk = torch.argmax(mp_next, dim=-1)
            zk = zm_next[torch.arange(len(z_flat), device=dev), bk].view(-1, K_m, d_z)
        d2_6 = torch.sum((zk - zc6_t.unsqueeze(1)) ** 2, dim=-1)
        best_k6 = torch.argmin(d2_6, dim=1)
        z6_best = zk[torch.arange(len(idx), device=dev), best_k6]
        l_ms_c = F.cross_entropy((F.normalize(z6_best, dim=-1) @ F.normalize(zc6_t, dim=-1).T) / 0.20, torch.arange(len(idx), device=dev))
        l_pi6 = F.cross_entropy(torch.log(torch.clamp(m_probs, 1e-5, 1.0)), best_k6.detach())

        l_inv_c = F.cross_entropy(cme_inv(torch.cat([zc0, zc1], dim=-1)), aid) if is_arm_batch else 0.0
        p_hc = cme_haz(zc0, ab)
        l_haz_c = torch.mean(pos_w * F.binary_cross_entropy(torch.clamp(p_hc, 1e-4, 1 - 1e-4), cb, reduction="none"))

        (l_jepa_c + l_wta_min + 0.25 * l_pi + 0.35 * l_pi6 + 0.70 * l_mode_bal + 0.75 * l_ms_c + 0.65 * l_inv_c + (0.45 * l_haz_c if is_arm_batch else 0.0)).backward()
        opt_cme.step()
        _ema_update(cme_enc, cme_tgt, tau=0.985)

    for _ep in range(epochs):
        r_perm = rng.permutation(ramp_indices)
        a_perm = rng.permutation(arm_indices)
        n_batches = max(len(r_perm), len(a_perm)) // batch_size + 1
        for bi in range(n_batches):
            rb = r_perm[(bi * batch_size) % len(r_perm) : ((bi * batch_size) % len(r_perm)) + batch_size]
            if len(rb) >= 32:
                _train_step_domain(rb, False)
            ab_idx = a_perm[(bi * batch_size) % len(a_perm) : ((bi * batch_size) % len(a_perm)) + batch_size]
            if len(ab_idx) >= 32:
                _train_step_domain(ab_idx, True)

    # ------------------------------------------------------------------
    # 3. Train Model-Free Visual Policy Baseline (Behavioral Cloning on safe demos)
    # ------------------------------------------------------------------
    mf_policy = ModelFreeVisualPolicy(n_actions=len(ARM_ACTIONS), d_z=d_z).to(dev)
    opt_mf = torch.optim.AdamW(mf_policy.parameters(), lr=1.2e-3, weight_decay=1e-4)
    if data["bc_pairs"]:
        bc_o = torch.from_numpy(np.stack([p[0] for p in data["bc_pairs"]], axis=0))
        bc_g = torch.from_numpy(np.stack([p[1] for p in data["bc_pairs"]], axis=0))
        bc_a = torch.tensor([p[2] for p in data["bc_pairs"]], dtype=torch.long)
        for _ in range(35):
            perm_b = rng.permutation(len(bc_a))
            for s in range(0, len(bc_a), 64):
                ib = perm_b[s : s + 64]
                opt_mf.zero_grad()
                logits = mf_policy(bc_o[ib].to(dev), bc_g[ib].to(dev))
                F.cross_entropy(logits, bc_a[ib].to(dev)).backward()
                opt_mf.step()

    # ------------------------------------------------------------------
    # 4. Run Collapse & Physical Grounding Diagnostics on Held-Out Sequences
    # ------------------------------------------------------------------
    det_enc.eval(); det_pred.eval(); det_haz.eval()
    cme_enc.eval(); cme_pred.eval(); cme_haz.eval(); mf_policy.eval()

    with torch.no_grad():
        # Evaluate latent geometry on held-out slice of ramp + arm observations
        ramp_tr_o = np.concatenate([s["obs"] for s in data["ramp_seqs"][:55]], axis=0)
        ramp_tr_s = np.concatenate([s["states"] for s in data["ramp_seqs"][:55]], axis=0)
        ramp_te_o = np.concatenate([s["obs"] for s in data["ramp_seqs"][55:]], axis=0)
        ramp_te_s = np.concatenate([s["states"] for s in data["ramp_seqs"][55:]], axis=0)

        arm_tr_o = np.concatenate([s["obs"] for s in data["arm_seqs"][:75]], axis=0)
        arm_tr_s = np.concatenate([s["states"] for s in data["arm_seqs"][:75]], axis=0)
        arm_te_o = np.concatenate([s["obs"] for s in data["arm_seqs"][75:]], axis=0)
        arm_te_s = np.concatenate([s["states"] for s in data["arm_seqs"][75:]], axis=0)

        def _enc_arr(enc_mod, arr):
            outs = []
            for s in range(0, len(arr), 256):
                outs.append(enc_mod(torch.from_numpy(arr[s : s + 256]).to(dev)).cpu().numpy())
            return np.concatenate(outs, axis=0)

        Z_cme_ramp_tr = _enc_arr(cme_enc, ramp_tr_o)
        Z_cme_ramp_te = _enc_arr(cme_enc, ramp_te_o)
        Z_cme_arm_tr = _enc_arr(cme_enc, arm_tr_o)
        Z_cme_arm_te = _enc_arr(cme_enc, arm_te_o)
        Z_det_arm_te = _enc_arr(det_enc, arm_te_o)

    collapse_cme = compute_collapse_metrics(np.concatenate([Z_cme_ramp_te, Z_cme_arm_te], axis=0))
    collapse_det = compute_collapse_metrics(Z_det_arm_te)
    probe_ramp = linear_probe_r2(Z_cme_ramp_tr, ramp_tr_s[:, :4], Z_cme_ramp_te, ramp_te_s[:, :4])
    probe_arm = linear_probe_r2(Z_cme_arm_tr, arm_tr_s[:, [0, 1, 2, 4]], Z_cme_arm_te, arm_te_s[:, [0, 1, 2, 4]])

    diag = {
        "train_seconds": round(time.time() - t_tr, 1),
        "collapse_cme_jepa": collapse_cme,
        "collapse_det_jepa": collapse_det,
        "linear_probe_ramp_r2": {
            "bx": probe_ramp["dim_0_r2"],
            "by": probe_ramp["dim_1_r2"],
            "vx": probe_ramp["dim_2_r2"],
            "vy": probe_ramp["dim_3_r2"],
        },
        "linear_probe_arm_r2": {
            "gx": probe_arm["dim_0_r2"],
            "gy": probe_arm["dim_1_r2"],
            "vx": probe_arm["dim_2_r2"],
            "slosh_theta": probe_arm["dim_3_r2"],
        },
    }

    ckpt = {
        "det_enc": det_enc.state_dict(),
        "det_pred": det_pred.state_dict(),
        "det_haz": det_haz.state_dict(),
        "cme_enc": cme_enc.state_dict(),
        "cme_pred": cme_pred.state_dict(),
        "cme_haz": cme_haz.state_dict(),
        "mf_policy": mf_policy.state_dict(),
        "d_z": d_z,
    }
    torch.save(ckpt, os.path.join(save_dir, "jepa_models.pt"))
    np.save(os.path.join(save_dir, "arm_transitions.npy"), np.array(data["arm_transitions"], dtype=object), allow_pickle=True)
    json.dump(diag, open(os.path.join(save_dir, "pretrain_diagnostics.json"), "w"), indent=2)
    print("Pretraining & collapse diagnostics saved:", json.dumps(diag, indent=2))
    return diag


if __name__ == "__main__":
    train_all_models("/Users/nandakishor/Desktop/rlagent/JEPA/artifacts", epochs=24)
