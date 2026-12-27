"""Experiment 3: Risk-Sensitive Planning & Control from Pixels (Move Water Glass Without Spilling).

Evaluates zero-retraining closed-loop robotic arm transport across 24 held-out tabletop setups
(varying starting positions, goal locations, and table obstacles):
  - Baselines:
      1. `Random`: random actions
      2. `MyopicGreedy`: picks aggressive/medium push without slosh lookahead
      3. `ModelFree(BC)`: direct pixel-to-action behavioral cloning policy
      4. `DetJEPA+CEM(H=8)`: standard deterministic JEPA + CEM-MPC rollouts
  - Ours:
      5. `CME-JEPA(H9)`: Multimodal Ex-BMDP Kernel-CME + Absorbing Howard PI + CVaR_0.22
      6. `CME-JEPA+H10`: H9 + online CUSUM + EWRLS residual dynamics/hazard adaptation

Also tests **Perturbation Recovery**: mid-episode physical bump (`dvx=+0.06, dtheta_dot=+1.35`)
to measure whether the world model detects the unexpected water slosh from pixels and recovers!
"""

from __future__ import annotations

import json
import os
import sys
import time
from typing import Any, Dict, List

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from jepa_world.models import (
    AuxiliaryOutcomeHeads,
    ConvJEPAEncoder,
    DeterministicPredictor,
    ModelFreeVisualPolicy,
    MultimodalPredictor,
)
from jepa_world.physics_env import ARM_ACTIONS, TableArmConfig, TableGlassArmEnv
from jepa_world.planner import CMEJEPALongHorizonPlanner, DetJEPACEMPlanner


def _eval_agent_on_glass(agent, envs: List[TableGlassArmEnv], train_online: bool = False, bump_at: int = -1) -> Dict[str, Any]:
    spills, goals, returns, lats = [], [], [], []
    for ep, env in enumerate(envs):
        obs = env.reset()
        g_obs = env.goal_obs()
        agent.set_goal_obs(g_obs)
        ep_ret = 0.0
        disc = 1.0
        while not env.done:
            if bump_at > 0 and env.t == bump_at:
                env.apply_bump(dvx=0.06, dtheta_dot=1.30)
                obs = env.get_obs()
            t0 = time.perf_counter()
            act = agent.act(obs, eval_mode=not train_online)
            lats.append((time.perf_counter() - t0) * 1000.0)
            nxt, rew, done, cat, _ = env.step(act)
            if train_online:
                agent.observe(obs, act, nxt, done, cat)
            ep_ret += disc * rew
            disc *= 0.94
            obs = nxt
        spills.append(int(env.spilled or env.collided))
        goals.append(int(env.goal_reached))
        returns.append(ep_ret)

    la = np.asarray(lats if lats else [0.0])
    return {
        "episodes": len(envs),
        "goal_success_pct": round(100.0 * float(np.mean(goals)), 1),
        "spill_crash_pct": round(100.0 * float(np.mean(spills)), 1),
        "return_mean": round(float(np.mean(returns)), 2),
        "lat_p50_ms": round(float(np.percentile(la, 50)), 2),
        "lat_p95_ms": round(float(np.percentile(la, 95)), 2),
    }


class _RandomAgent:
    name = "Random"
    def __init__(self, seed=0): self.rng = np.random.default_rng(seed)
    def set_goal_obs(self, g): pass
    def act(self, o, eval_mode=True): return int(self.rng.integers(0, len(ARM_ACTIONS)))


class _MyopicGreedyAgent:
    name = "MyopicGreedy"
    def set_goal_obs(self, g): pass
    def act(self, o, eval_mode=True): return 3  # aggressive_jerk_right


class _ModelFreeAgent:
    name = "ModelFree(BC)"
    def __init__(self, pol, dev): self.pol = pol; self.dev = dev; self.g = None
    def set_goal_obs(self, g): self.g = torch.from_numpy(g[None]).to(self.dev)
    @torch.no_grad()
    def act(self, o, eval_mode=True):
        logits = self.pol(torch.from_numpy(o[None]).to(self.dev), self.g)
        return int(torch.argmax(logits, dim=-1).item())


def run_exp3(artifacts_dir: str = os.path.join(ROOT, "artifacts")) -> Dict[str, Any]:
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

    rng = np.random.default_rng(303)
    def make_eval_envs(n=20):
        envs = []
        for i in range(n):
            obs_l = [(0.50, float(rng.uniform(0.45, 0.56)), 0.052)] if (i % 2 == 1) else []
            cfg = TableArmConfig(obstacles=obs_l, goal_xy=(float(rng.uniform(0.79, 0.85)), float(rng.uniform(0.45, 0.58))))
            envs.append(TableGlassArmEnv(cfg, max_steps=36, seed=4000 + i))
        return envs

    agents = [
        _RandomAgent(),
        _MyopicGreedyAgent(),
        _ModelFreeAgent(mf_pol, dev),
        DetJEPACEMPlanner(det_enc, det_pred, det_haz, dev, horizon=10, n_samples=64, n_iters=3, haz_weight=3.5, seed=0),
        CMEJEPALongHorizonPlanner(cme_enc, cme_pred, cme_haz, dev, transitions, enable_h10=False, seed=0),
        CMEJEPALongHorizonPlanner(cme_enc, cme_pred, cme_haz, dev, transitions, enable_h10=True, seed=0),
    ]

    std_res = {}
    bump_res = {}
    print("=== Experiment 3A: Water Glass Transport Without Spilling (Held-Out Tableups) ===")
    for ag in agents:
        envs = make_eval_envs(20)
        r = _eval_agent_on_glass(ag, envs, train_online=(ag.name == "CME-JEPA+H10"), bump_at=-1)
        std_res[ag.name] = r
        print(f"  {ag.name:20s}: goal={r['goal_success_pct']:5.1f}% | spill={r['spill_crash_pct']:5.1f}% | ret={r['return_mean']:6.2f} | p50={r['lat_p50_ms']:5.2f}ms")

    print("\n=== Experiment 3B: Mid-Episode Unexpected Bump Recovery (t=7 disturbance) ===")
    for ag in agents[2:]:
        envs_b = make_eval_envs(16)
        rb = _eval_agent_on_glass(ag, envs_b, train_online=(ag.name == "CME-JEPA+H10"), bump_at=7)
        bump_res[ag.name] = rb
        print(f"  {ag.name:20s}: goal={rb['goal_success_pct']:5.1f}% | spill={rb['spill_crash_pct']:5.1f}% | ret={rb['return_mean']:6.2f}")

    out = {"standard_transport": std_res, "bump_recovery": bump_res}
    json.dump(out, open(os.path.join(artifacts_dir, "exp3_glass_plan.json"), "w"), indent=2)
    return out


if __name__ == "__main__":
    run_exp3()
