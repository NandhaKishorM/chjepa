"""Experiment 2: Multimodal Physical Uncertainty (Ball + Obstacle Branching Futures).

Places an obstacle right in the ball's path with micro-contact uncertainty (`contact_jitter = 0.45`)
so physical outcomes genuinely bifurcate across:
  - Future A: Ball deflects Left (y > oy)
  - Future B: Ball deflects Right (y < oy)
  - Future C: Ball stops / bounces back before obstacle
  - Future D: Ball passes obstacle cleanly without striking

Compares Deterministic MSE-JEPA (which averages Left + Right into an invalid straight-through mean!)
against our Multimodal Stochastic CME-JEPA (`K = 6` Winner-Takes-All latent modes + branch probs).
"""

from __future__ import annotations

import json
import os
import sys
from typing import Any, Dict, List

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from experiments.run_exp1_physics import decode_state, fit_frozen_readout
from jepa_world.models import ConvJEPAEncoder, DeterministicPredictor, MultimodalPredictor
from jepa_world.physics_env import BallRampEnv, RampConfig

BRANCHES = ("A_left", "B_right", "C_stop", "D_pass_clean")


def _classify_pos(bx: float, by: float, ox: float, oy: float, hh: float) -> str:
    if bx > ox + 0.08:
        if abs(by - oy) <= hh + 0.03:
            return "D_pass_clean"
        return "A_left" if by > oy else "B_right"
    if by > oy + hh * 0.65:
        return "A_left"
    if by < oy - hh * 0.65:
        return "B_right"
    return "C_stop"


def run_exp2(artifacts_dir: str = os.path.join(ROOT, "artifacts")) -> Dict[str, Any]:
    ckpt = torch.load(os.path.join(artifacts_dir, "jepa_models.pt"), map_location="cpu", weights_only=True)
    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    d_z = int(ckpt["d_z"])

    det_enc = ConvJEPAEncoder(6, d_z).to(dev); det_enc.load_state_dict(ckpt["det_enc"]); det_enc.eval()
    det_pred = DeterministicPredictor(d_z, 4).to(dev); det_pred.load_state_dict(ckpt["det_pred"]); det_pred.eval()
    cme_enc = ConvJEPAEncoder(6, d_z).to(dev); cme_enc.load_state_dict(ckpt["cme_enc"]); cme_enc.eval()
    cme_pred = MultimodalPredictor(d_z, 4, n_modes=6).to(dev); cme_pred.load_state_dict(ckpt["cme_pred"]); cme_pred.eval()

    # Fit readout ONLY on clean observed rollouts
    rng = np.random.default_rng(123)
    probe_seqs = []
    for ep in range(45):
        cfg = RampConfig(
            ramp_angle_deg=23.5,
            obstacle_pos=(0.62, float(rng.uniform(0.42, 0.58))),
            obstacle_size=(0.045, 0.065),
            contact_jitter=0.45,
            restitution=0.72,
        )
        e = BallRampEnv(cfg, seed=200 + ep)
        ob = e.reset(bx=0.14, by=float(rng.uniform(0.36, 0.64)))
        obss, sts = [ob], [e.state_vector()]
        for _ in range(32):
            ob, _ = e.step()
            obss.append(ob); sts.append(e.state_vector())
        probe_seqs.append({"obs": np.stack(obss), "states": np.stack(sts)})

    W_det = fit_frozen_readout(det_enc, probe_seqs, dev)
    W_cme = fit_frozen_readout(cme_enc, probe_seqs, dev)

    # Evaluate across 12 branching obstacle setups (each with 30 ground-truth Monte Carlo futures)
    H = 34
    zero_a = torch.zeros(1, 4, device=dev)
    tv_det_list, tv_cme_list = [], []
    rec_det_list, rec_cme_list = [], []
    brier_det_list, brier_cme_list = [], []
    example_cases: List[Dict[str, Any]] = []

    for i in range(12):
        ox, oy = 0.62, 0.50
        # Near obstacle center & corner edge where micro-contact uncertainty genuinely splits futures!
        by0 = 0.50 + ((i % 4) - 1.5) * 0.016
        cfg = RampConfig(
            ramp_angle_deg=24.0,
            obstacle_pos=(ox, oy),
            obstacle_size=(0.042, 0.052),
            contact_jitter=0.60,
            restitution=0.75,
        )

        # True empirical branch probabilities via 30 stochastic physical rollouts from exact same obs_0
        true_counts = {b: 0 for b in BRANCHES}
        obs0 = None
        for mc in range(30):
            e_mc = BallRampEnv(cfg, seed=7000 + i * 50 + mc)
            o0 = e_mc.reset(bx=0.14, by=by0)
            if obs0 is None:
                obs0 = o0
            for _ in range(H):
                e_mc.step()
            true_counts[e_mc.classify_outcome(ox, oy)] += 1
        p_true = np.array([true_counts[b] / 30.0 for b in BRANCHES], dtype=np.float64)

        with torch.no_grad():
            x0 = torch.from_numpy(obs0[None]).to(dev)
            # 1. Deterministic JEPA: single collapsed trajectory -> 1-hot branch
            zd = det_enc(x0)
            for _ in range(H):
                zd = det_pred(zd, zero_a)
            s_det = decode_state(zd.cpu().numpy(), W_det)[0]
            b_det = _classify_pos(float(s_det[0]), float(s_det[1]), ox, oy, cfg.obstacle_size[1])
            p_det = np.array([1.0 if b == b_det else 0.0 for b in BRANCHES], dtype=np.float64)

            # 2. Multimodal Stochastic CME-JEPA: advance to contact window (step 16), then branch all K=6 modes!
            zc = cme_enc(x0)
            for _ in range(16):
                zm, mp = cme_pred(zc, zero_a)
                zc = zm[:, int(torch.argmax(mp[0]).item())]

            zm_branch, mp_branch = cme_pred(zc, zero_a)  # (1, K, d_z), (1, K)
            K = zm_branch.shape[1]
            zk = zm_branch[0]  # (K, d_z)
            ak = torch.zeros(K, 4, device=dev)
            for _ in range(H - 17):
                zmk, mpk = cme_pred(zk, ak)
                bk = torch.argmax(mpk, dim=-1)
                zk = zmk[torch.arange(K, device=dev), bk]
            s_modes = decode_state(zk.cpu().numpy(), W_cme)
            pi_modes = mp_branch[0].cpu().numpy()

            p_cme = np.zeros(len(BRANCHES), dtype=np.float64)
            mode_branches = []
            for k in range(K):
                bk = _classify_pos(float(s_modes[k, 0]), float(s_modes[k, 1]), ox, oy, cfg.obstacle_size[1])
                p_cme[BRANCHES.index(bk)] += float(pi_modes[k])
                mode_branches.append({"mode": k, "prob": round(float(pi_modes[k]), 3), "branch": bk, "xy": [round(float(s_modes[k, 0]), 3), round(float(s_modes[k, 1]), 3)]})
            p_cme /= max(p_cme.sum(), 1e-8)

        # Total Variation distance (0=exact match, 1=disjoint), Mode Recall, & Brier Score
        tv_det = 0.5 * float(np.sum(np.abs(p_true - p_det)))
        tv_cme = 0.5 * float(np.sum(np.abs(p_true - p_cme)))
        active_true = p_true >= 0.06
        rec_det = float(np.sum((p_det >= 0.05) & active_true)) / max(1, int(np.sum(active_true)))
        rec_cme = float(np.sum((p_cme >= 0.05) & active_true)) / max(1, int(np.sum(active_true)))
        brier_det = float(np.mean((p_true - p_det) ** 2))
        brier_cme = float(np.mean((p_true - p_cme) ** 2))

        tv_det_list.append(tv_det); tv_cme_list.append(tv_cme)
        rec_det_list.append(rec_det); rec_cme_list.append(rec_cme)
        brier_det_list.append(brier_det); brier_cme_list.append(brier_cme)

        if i in (0, 2, 4):
            example_cases.append({
                "case": i,
                "by0": round(by0, 3),
                "true_dist": {b: round(float(p_true[j]), 3) for j, b in enumerate(BRANCHES)},
                "det_jepa_dist": {b: round(float(p_det[j]), 3) for j, b in enumerate(BRANCHES)},
                "cme_jepa_dist": {b: round(float(p_cme[j]), 3) for j, b in enumerate(BRANCHES)},
                "modes": mode_branches,
            })

    res = {
        "total_variation_dist_lower_better": {
            "det_jepa": round(float(np.mean(tv_det_list)), 4),
            "cme_jepa": round(float(np.mean(tv_cme_list)), 4),
        },
        "plausible_future_mode_recall_pct": {
            "det_jepa": round(100.0 * float(np.mean(rec_det_list)), 1),
            "cme_jepa": round(100.0 * float(np.mean(rec_cme_list)), 1),
        },
        "brier_score_lower_better": {
            "det_jepa": round(float(np.mean(brier_det_list)), 4),
            "cme_jepa": round(float(np.mean(brier_cme_list)), 4),
        },
        "examples": example_cases,
    }
    json.dump(res, open(os.path.join(artifacts_dir, "exp2_uncertainty.json"), "w"), indent=2)
    print("=== Experiment 2 (Multimodal Uncertainty: Branching Futures) ===")
    print(json.dumps({k: v for k, v in res.items() if k != "examples"}, indent=2))
    return res


if __name__ == "__main__":
    run_exp2()
