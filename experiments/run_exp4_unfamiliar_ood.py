"""Experiment 4: Zero-Backprop Generalization to Completely Unfamiliar Physical Environments.

Changes the physical world WITHOUT gradient retraining of any neural network weights:
  - OOD 1 (`Tall Wine Glass`): Unseen tall narrow silhouette, 38% tighter spill threshold (0.26 rad),
    higher natural slosh frequency (5.2 rad/s), stronger coupling (6.2).
  - OOD 2 (`Icy Table Surface`): Blue-white icy tabletop with 1.70x slip multiplier (lower drag,
    stronger acceleration slosh -> standard trajectories overshoot & spill!).
  - OOD 3 (`Unfamiliar Obstacles + Shifted Table`): Unseen orange/violet double obstacle wall
    requiring novel avoidance paths.
  - OOD 4 (`Steep Unseen Ramp 32° + New Ball Color/Size`): Ball & ramp unseen physics prediction.
  - Plus `Retention`: Re-evaluate on original standard mug after adapting to all OOD rooms (`H10` Perm vs Trans!).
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
from experiments.run_exp3_glass_plan import _ModelFreeAgent, _eval_agent_on_glass
from jepa_world.models import (
    AuxiliaryOutcomeHeads,
    ConvJEPAEncoder,
    DeterministicPredictor,
    ModelFreeVisualPolicy,
    MultimodalPredictor,
)
from jepa_world.physics_env import ARM_ACTIONS, BallRampEnv, RampConfig, TableArmConfig, TableGlassArmEnv
from jepa_world.planner import CMEJEPALongHorizonPlanner, DetJEPACEMPlanner


def _make_ood_arm_envs(kind: str, n: int, seed_base: int) -> List[TableGlassArmEnv]:
    envs = []
    for i in range(n):
        if kind == "tall_wine_glass":
            cfg = TableArmConfig(
                container_shape="tall_wine_glass",
                spill_angle_rad=0.26,
                slosh_freq=5.2,
                slosh_gain=6.2,
                obstacles=[(0.52, 0.44 if i % 2 == 0 else 0.58, 0.048)],
            )
        elif kind == "icy_surface":
            cfg = TableArmConfig(
                container_shape="standard_mug",
                spill_angle_rad=0.38,
                friction_slip=1.68,
                table_color=(206, 224, 238),
                obstacles=[(0.50, 0.50, 0.050)],
            )
        elif kind == "unseen_double_obstacles":
            cfg = TableArmConfig(
                container_shape="wide_bowl",
                spill_angle_rad=0.45,
                slosh_freq=3.8,
                slosh_gain=4.8,
                obstacle_color=(158, 62, 112),
                obstacles=[(0.42, 0.42, 0.055), (0.60, 0.58, 0.055)],
                goal_xy=(0.84, 0.48),
            )
        else:  # standard retention
            cfg = TableArmConfig(obstacles=[(0.50, 0.50, 0.050)])
        envs.append(TableGlassArmEnv(cfg, max_steps=36, seed=seed_base + i))
    return envs


def run_exp4(artifacts_dir: str = os.path.join(ROOT, "artifacts")) -> Dict[str, Any]:
    ckpt = torch.load(os.path.join(artifacts_dir, "jepa_models.pt"), map_location="cpu", weights_only=True)
    transitions = list(np.load(os.path.join(artifacts_dir, "arm_transitions.npy"), allow_pickle=True))
    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    d_z = int(ckpt["d_z"])

    det_enc = ConvJEPAEncoder(6, d_z).to(dev); det_enc.load_state_dict(ckpt["det_enc"]); det_enc.eval()
    det_pred = DeterministicPredictor(d_z, 4).to(dev); det_pred.load_state_dict(ckpt["det_pred"]); det_pred.eval()
    det_haz = AuxiliaryOutcomeHeads(d_z, 4).to(dev); det_haz.load_state_dict(ckpt["det_haz"]); det_haz.eval()

    cme_enc = ConvJEPAEncoder(6, d_z).to(dev); cme_enc.load_state_dict(ckpt["cme_enc"]); cme_enc.eval()
    cme_pred = MultimodalPredictor(d_z, 4, n_modes=6).to(dev); cme_pred.load_state_dict(ckpt["cme_pred"]); cme_pred.eval()
    cme_haz = AuxiliaryOutcomeHeads(d_z, 4).to(dev); cme_haz.load_state_dict(ckpt["cme_haz"]); cme_haz.eval()
    mf_pol = ModelFreeVisualPolicy(len(ARM_ACTIONS), d_z).to(dev); mf_pol.load_state_dict(ckpt["mf_policy"]); mf_pol.eval()

    mf_agent = _ModelFreeAgent(mf_pol, dev)
    det_agent = DetJEPACEMPlanner(det_enc, det_pred, det_haz, dev, horizon=8, n_samples=64, n_iters=3, seed=0)
    h9_agent = CMEJEPALongHorizonPlanner(cme_enc, cme_pred, cme_haz, dev, transitions, enable_h10=False, seed=0)
    h10_agent = CMEJEPALongHorizonPlanner(cme_enc, cme_pred, cme_haz, dev, transitions, enable_h10=True, seed=0)

    ood_results = {}
    print("=== Experiment 4A: Unfamiliar Physical Arm/Glass Environments (Zero Neural Retraining!) ===")
    for ood_kind in ("tall_wine_glass", "icy_surface", "unseen_double_obstacles"):
        # H10 gets 6 gentle online probe episodes (ZERO gradient updates!), then all evaluated on 14 held-out OOD episodes
        probe_envs = _make_ood_arm_envs(ood_kind, 6, seed_base=8100 + hash(ood_kind) % 500)
        _ = _eval_agent_on_glass(h10_agent, probe_envs, train_online=True)

        eval_envs_base = _make_ood_arm_envs(ood_kind, 14, seed_base=9100 + hash(ood_kind) % 500)
        res_mf = _eval_agent_on_glass(mf_agent, _make_ood_arm_envs(ood_kind, 14, seed_base=9100 + hash(ood_kind) % 500))
        res_det = _eval_agent_on_glass(det_agent, _make_ood_arm_envs(ood_kind, 14, seed_base=9100 + hash(ood_kind) % 500))
        res_h9 = _eval_agent_on_glass(h9_agent, _make_ood_arm_envs(ood_kind, 14, seed_base=9100 + hash(ood_kind) % 500))
        res_h10 = _eval_agent_on_glass(h10_agent, eval_envs_base, train_online=False)
        ood_results[ood_kind] = {
            "ModelFree(BC)": res_mf,
            "DetJEPA+CEM": res_det,
            "CME-JEPA(H9-0shot)": res_h9,
            "CME-JEPA+H10": res_h10,
            "h10_cusum_shifts": h10_agent.shift_count,
        }
        print(f"  OOD [{ood_kind:23s}]:")
        print(f"    ModelFree(BC)   : goal={res_mf['goal_success_pct']:5.1f}% spill={res_mf['spill_crash_pct']:5.1f}%")
        print(f"    DetJEPA+CEM     : goal={res_det['goal_success_pct']:5.1f}% spill={res_det['spill_crash_pct']:5.1f}%")
        print(f"    CME-JEPA(H9 0sh): goal={res_h9['goal_success_pct']:5.1f}% spill={res_h9['spill_crash_pct']:5.1f}%")
        print(f"    CME-JEPA+H10    : goal={res_h10['goal_success_pct']:5.1f}% spill={res_h10['spill_crash_pct']:5.1f}% (shifts={h10_agent.shift_count})")

    # Retention check back on standard mug after adapting to all 3 unfamiliar OOD worlds!
    ret_envs = _make_ood_arm_envs("standard", 14, seed_base=9900)
    res_ret_h10 = _eval_agent_on_glass(h10_agent, ret_envs, train_online=False)
    ood_results["retention_standard_after_ood"] = res_ret_h10
    print(f"  Retention [Standard Mug after OOD]: goal={res_ret_h10['goal_success_pct']:5.1f}% spill={res_ret_h10['spill_crash_pct']:5.1f}%")

    # Experiment 4B: Steep Unseen Ramp (32 deg, green ball, icy surface) physics rollout check
    rng = np.random.default_rng(404)
    probe_seqs = []
    for ep in range(30):
        e = BallRampEnv(RampConfig(ramp_angle_deg=22.0), seed=600 + ep)
        ob = e.reset()
        obss, sts = [ob], [e.state_vector()]
        for _ in range(24):
            ob, _ = e.step(); obss.append(ob); sts.append(e.state_vector())
        probe_seqs.append({"obs": np.stack(obss), "states": np.stack(sts)})
    W_cme = fit_frozen_readout(cme_enc, probe_seqs, dev)

    ood_ramp_errs, pers_errs = [], []
    zero_a = torch.zeros(1, 4, device=dev)
    for i in range(12):
        cfg_ood = RampConfig(
            ramp_angle_deg=32.0,
            friction=0.03,
            ball_color=(48, 172, 112),
            table_color=(204, 222, 236),
            obstacle_pos=(0.66, 0.50),
            obstacle_size=(0.045, 0.06),
        )
        e = BallRampEnv(cfg_ood, seed=9500 + i)
        obs0 = e.reset(bx=0.12, by=float(rng.uniform(0.36, 0.64)))
        true_xy = [e.state_vector()[:2]]
        for _ in range(20):
            e.step(); true_xy.append(e.state_vector()[:2])
        with torch.no_grad():
            zc = cme_enc(torch.from_numpy(obs0[None]).to(dev))
            for _ in range(20):
                zm, mp = cme_pred(zc, zero_a)
                zc = torch.sum(zm * mp.unsqueeze(-1), dim=1)
        pred_xy = decode_state(zc.cpu().numpy(), W_cme)[0, :2]
        ood_ramp_errs.append(float(np.linalg.norm(pred_xy - true_xy[-1])))
        pers_errs.append(float(np.linalg.norm(true_xy[0] - true_xy[-1])))

    ood_results["ood_ramp_32deg_green_ball"] = {
        "persistence_final_err": round(float(np.mean(pers_errs)), 4),
        "cme_jepa_0shot_final_err": round(float(np.mean(ood_ramp_errs)), 4),
    }
    print("  OOD Ramp (32 deg + green ball + icy surface):", ood_results["ood_ramp_32deg_green_ball"])

    json.dump(ood_results, open(os.path.join(artifacts_dir, "exp4_unfamiliar_ood.json"), "w"), indent=2)
    return ood_results


if __name__ == "__main__":
    run_exp4()
