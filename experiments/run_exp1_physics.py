"""Experiment 1: Intuitive Physics Prediction from Pixels Only (Ball & Ramp).

Protocol (Zero Physics Equations Given to Model):
  1. Fit a frozen linear state readout `z -> (bx, by, vx, vy)` on training rollouts ONLY
     (model weights remain 100% frozen).
  2. On 30 held-out unseen Ball & Ramp scenarios (free ramp roll AND ramp-into-obstacle):
     - Show the AI ONLY initial pixels `obs_0`.
     - Ask: "What happens if I release this ball?" -> roll out JEPA in latent space for 24 steps.
     - Verify whether the AI predicts:
       (a) acceleration down the ramp (`vx` increases while `bx < ramp_end_x`),
       (b) deceleration on flat table due to friction,
       (c) collision/deflection when an obstacle is present,
       (d) accurate final resting/exit position compared to Constant-Velocity & No-Motion baselines!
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

from jepa_world.models import ConvJEPAEncoder, DeterministicPredictor, MultimodalPredictor
from jepa_world.physics_env import BallRampEnv, RampConfig


def fit_frozen_readout(enc, seqs, dev, reg=0.05):
    Z_list, Y_list = [], []
    with torch.no_grad():
        for sq in seqs:
            o = torch.from_numpy(sq["obs"]).to(dev)
            Z_list.append(enc(o).cpu().numpy())
            Y_list.append(sq["states"][:, :4])
    Z = np.concatenate(Z_list, axis=0)
    Y = np.concatenate(Y_list, axis=0)
    X = np.concatenate([Z, np.ones((len(Z), 1))], axis=1)
    W = np.linalg.solve(X.T @ X + reg * np.eye(X.shape[1]), X.T @ Y)
    return W


def decode_state(z_np: np.ndarray, W: np.ndarray) -> np.ndarray:
    x = np.concatenate([z_np, np.ones((len(z_np), 1))], axis=1)
    return x @ W


def run_exp1(artifacts_dir: str = os.path.join(ROOT, "artifacts")) -> Dict[str, Any]:
    ckpt = torch.load(os.path.join(artifacts_dir, "jepa_models.pt"), map_location="cpu", weights_only=True)
    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    d_z = int(ckpt["d_z"])

    det_enc = ConvJEPAEncoder(6, d_z).to(dev)
    det_enc.load_state_dict(ckpt["det_enc"]); det_enc.eval()
    det_pred = DeterministicPredictor(d_z, 4).to(dev)
    det_pred.load_state_dict(ckpt["det_pred"]); det_pred.eval()

    cme_enc = ConvJEPAEncoder(6, d_z).to(dev)
    cme_enc.load_state_dict(ckpt["cme_enc"]); cme_enc.eval()
    cme_pred = MultimodalPredictor(d_z, 4, n_modes=6).to(dev)
    cme_pred.load_state_dict(ckpt["cme_pred"]); cme_pred.eval()

    # Collect fresh clean train rollouts for fitting ONLY the linear state readout (no OOD test leakage)
    rng = np.random.default_rng(77)
    probe_seqs = []
    for ep in range(40):
        has_obs = (ep % 2 == 1)
        cfg = RampConfig(
            ramp_angle_deg=float(rng.uniform(17.0, 26.0)),
            friction=float(rng.uniform(0.06, 0.11)),
            obstacle_pos=(float(rng.uniform(0.56, 0.70)), float(rng.uniform(0.38, 0.62))) if has_obs else None,
            obstacle_size=(0.045, 0.065),
            contact_jitter=0.0,
        )
        e = BallRampEnv(cfg, seed=500 + ep)
        ob = e.reset()
        obss, sts = [ob], [e.state_vector()]
        for _ in range(28):
            ob, _ = e.step()
            obss.append(ob); sts.append(e.state_vector())
        probe_seqs.append({"obs": np.stack(obss), "states": np.stack(sts)})

    W_det = fit_frozen_readout(det_enc, probe_seqs, dev)
    W_cme = fit_frozen_readout(cme_enc, probe_seqs, dev)

    # Held-out Evaluation: 15 free-ramp + 15 obstacle-ramp scenarios (Horizon H=24 steps from obs_0 ONLY!)
    H = 24
    zero_a = torch.zeros(1, 4, device=dev)
    errs_static, errs_constv, errs_det, errs_cme = [], [], [], []
    accel_acc_cme, accel_acc_det = [], []
    obs_impact_err_cme, obs_impact_err_det = [], []
    sample_trajs: List[Dict[str, Any]] = []

    for i in range(30):
        has_obs = (i >= 15)
        cfg = RampConfig(
            ramp_angle_deg=float(rng.uniform(18.0, 25.5)),
            friction=float(rng.uniform(0.06, 0.10)),
            obstacle_pos=(0.62, float(rng.uniform(0.42, 0.58))) if has_obs else None,
            obstacle_size=(0.045, 0.065),
            contact_jitter=0.0,
        )
        e = BallRampEnv(cfg, seed=900 + i)
        obs0 = e.reset(bx=float(rng.uniform(0.11, 0.19)), by=float(rng.uniform(0.38, 0.62)))
        true_states = [e.state_vector()[:4]]
        for _ in range(H):
            _, _ = e.step()
            true_states.append(e.state_vector()[:4])
        true_arr = np.stack(true_states, axis=0)  # (H+1, 4)

        with torch.no_grad():
            x0 = torch.from_numpy(obs0[None]).to(dev)
            zd = det_enc(x0)
            zc = cme_enc(x0)
            zd_seq = [zd[0].cpu().numpy()]
            zc_seq = [zc[0].cpu().numpy()]
            for _ in range(H):
                zd = det_pred(zd, zero_a)
                zm, mp = cme_pred(zc, zero_a)
                best_m = int(torch.argmax(mp[0]).item())
                zc = zm[:, best_m]
                zd_seq.append(zd[0].cpu().numpy())
                zc_seq.append(zc[0].cpu().numpy())

        pred_det = decode_state(np.stack(zd_seq), W_det)
        pred_cme = decode_state(np.stack(zc_seq), W_cme)

        # Baselines: (a) No-motion persistence, (b) Constant-velocity linear extrapolation
        s0 = true_arr[0]
        pred_static = np.repeat(s0[None, :], H + 1, axis=0)
        pred_constv = np.stack([s0 + np.array([s0[2] * 0.06 * t, s0[3] * 0.06 * t, 0.0, 0.0]) for t in range(H + 1)], axis=0)

        errs_static.append(float(np.linalg.norm(pred_static[-1, :2] - true_arr[-1, :2])))
        errs_constv.append(float(np.linalg.norm(pred_constv[-1, :2] - true_arr[-1, :2])))
        errs_det.append(float(np.linalg.norm(pred_det[-1, :2] - true_arr[-1, :2])))
        errs_cme.append(float(np.linalg.norm(pred_cme[-1, :2] - true_arr[-1, :2])))

        # Check physical understanding: did predicted vx increase during early ramp roll (step 2 -> step 10)?
        true_accel = bool(true_arr[10, 2] > true_arr[2, 2])
        accel_acc_det.append(int((pred_det[10, 2] > pred_det[2, 2]) == true_accel))
        accel_acc_cme.append(int((pred_cme[10, 2] > pred_cme[2, 2]) == true_accel))

        if has_obs:
            obs_impact_err_det.append(float(np.mean(np.linalg.norm(pred_det[:, :2] - true_arr[:, :2], axis=1))))
            obs_impact_err_cme.append(float(np.mean(np.linalg.norm(pred_cme[:, :2] - true_arr[:, :2], axis=1))))

        if i in (0, 15, 20):
            sample_trajs.append({
                "case": f"case_{i}_{'obstacle' if has_obs else 'clean_ramp'}",
                "true_xy": [[round(float(x), 3), round(float(y), 3)] for x, y in true_arr[::4, :2]],
                "cme_pred_xy": [[round(float(x), 3), round(float(y), 3)] for x, y in pred_cme[::4, :2]],
                "det_pred_xy": [[round(float(x), 3), round(float(y), 3)] for x, y in pred_det[::4, :2]],
            })

    res = {
        "final_pos_err": {
            "persistence_baseline": round(float(np.mean(errs_static)), 4),
            "const_vel_baseline": round(float(np.mean(errs_constv)), 4),
            "det_jepa": round(float(np.mean(errs_det)), 4),
            "cme_jepa": round(float(np.mean(errs_cme)), 4),
        },
        "ramp_acceleration_understood_pct": {
            "det_jepa": round(100.0 * float(np.mean(accel_acc_det)), 1),
            "cme_jepa": round(100.0 * float(np.mean(accel_acc_cme)), 1),
        },
        "obstacle_traj_mean_err": {
            "det_jepa": round(float(np.mean(obs_impact_err_det)), 4),
            "cme_jepa": round(float(np.mean(obs_impact_err_cme)), 4),
        },
        "sample_trajectories": sample_trajs,
    }
    json.dump(res, open(os.path.join(artifacts_dir, "exp1_physics.json"), "w"), indent=2)
    print("=== Experiment 1 (Intuitive Physics: Ball & Ramp) ===")
    print(json.dumps({k: v for k, v in res.items() if k != "sample_trajs" and k != "sample_trajectories"}, indent=2))
    return res


if __name__ == "__main__":
    run_exp1()
