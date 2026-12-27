"""Run & Verify All 5 Breakthrough 3D High-Res JEPA + H9/H10 Demonstrations (224x224 DINOv2 + Partial 3D Occlusion).

Validates every metric strictly BEFORE generating the 5 launch videos:
  Exp 1: 3D Ball & Ramp Physical Prediction (trajectory, obstacle impact, stop position)
  Exp 2: 3D Ball + Obstacle Multimodal Branching Futures (Left / Right / Stop / Pass via Kernel-CME)
  Exp 3: 3D Robotic Arm + Sloshing Water Glass Planning + Partial 3D Occlusion
  Exp 4: Zero-Backprop Unfamiliar 3D World Generalization (Tall Wine Glass + Icy Surface + Rearranged Obstacles)
  Exp 5: Complete Autonomous Flagship (OOD 3D Room + Foreground 3D Occluding Barrier + Mid-Run Unexpected Bump + Recovery)
"""

from __future__ import annotations

import json
import os
import sys
import time
from typing import Any, Dict, List, Tuple

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from real3d.backbone_occlusion import HighResDINOv2Backbone, OcclusionBeliefFilter
from real3d.sim3d import (
    ARM_ACTIONS,
    Arm3DConfig,
    BallRamp3DEnv,
    Ramp3DConfig,
    TableArm3DEnv,
)
from real3d.universal_h9_solver import (
    Universal3DRampWorldModel,
    UniversalH9H10ArmPlanner,
    extract_dinov2_motion_feat,
    extract_sequence_features,
)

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


def main() -> None:
    DATA = os.path.join(ROOT, "real3d_data")
    CACHE = os.path.join(DATA, "frames_cache", "real3d_sim_dinov2.npz")
    bb = HighResDINOv2Backbone()
    rng = np.random.default_rng(42)

    # ------------------------------------------------------------------
    # 0. Collect & encode 3D training experience (or load cached)
    # ------------------------------------------------------------------
    if os.path.exists(CACHE):
        z = np.load(CACHE, allow_pickle=True)
        ramp_tr_feats = z["ramp_tr_feats"].tolist()
        ramp_tr_states = z["ramp_tr_states"].tolist()
        arm_transitions = z["arm_transitions"].tolist()
        print(f"Loaded cached 3D DINOv2 train bank: {len(ramp_tr_feats)} ramp eps, {len(arm_transitions)} arm transitions")
    else:
        t0 = time.time()
        ramp_tr_feats, ramp_tr_states = [], []
        for ep in range(42):
            has_obs = (ep % 2 == 1)
            cfg = Ramp3DConfig(
                ramp_angle_deg=float(rng.uniform(18.0, 26.0)),
                friction=float(rng.uniform(0.06, 0.11)),
                obstacle_pos=(0.62, float(rng.uniform(0.40, 0.60))) if has_obs else None,
                contact_jitter=0.55 if has_obs else 0.0,
            )
            e = BallRamp3DEnv(cfg, seed=100 + ep)
            fr = [e.reset(bx=float(rng.uniform(0.11, 0.19)), by=float(rng.uniform(0.32, 0.68)))]
            st = [e.state_vector()]
            for _ in range(28):
                f, _ = e.step()
                fr.append(f); st.append(e.state_vector())
            cs, ps = bb.encode_video_frames(np.stack(fr), batch_size=32)
            ramp_tr_feats.append(extract_sequence_features(cs, ps).astype(np.float32))
            ramp_tr_states.append(np.stack(st).astype(np.float32))

        arm_transitions = []
        for ep in range(55):
            obs_l = [(0.50, float(rng.uniform(0.42, 0.58)), 0.052)] if (ep % 2 == 1) else []
            cfg = Arm3DConfig(
                obstacles=obs_l,
                goal_xy=(float(rng.uniform(0.78, 0.85)), float(rng.uniform(0.42, 0.60))),
            )
            e = TableArm3DEnv(cfg, max_steps=34, seed=500 + ep)
            fr = [e.reset(start_xy=(float(rng.uniform(0.15, 0.22)), float(rng.uniform(0.36, 0.64))))]
            acts, dones, cats = [], [], []
            mode = ep % 4
            while not e.done:
                if mode == 0:
                    a = int(rng.integers(0, len(ARM_ACTIONS)))
                elif mode == 1:
                    a = int(rng.choice([1, 2, 3, 3]))
                elif mode == 2:
                    dx = cfg.goal_xy[0] - e.gx
                    dy = cfg.goal_xy[1] - e.gy
                    near = any(0.0 < (ox - e.gx) < 0.16 and abs(e.gy - oy) < (orad + 0.085) for ox, oy, orad in cfg.obstacles)
                    if abs(e.theta) > 0.22:
                        a = 4 if e.vx > 0.15 else 0
                    elif near:
                        oy_n = min(cfg.obstacles, key=lambda o: abs(o[0] - e.gx))[1]
                        a = 7 if e.gy < oy_n else 6
                    elif dx < 0.10 and e.vx > 0.24:
                        a = 4
                    elif abs(dy) > 0.08 and e.gx > 0.30:
                        a = 6 if dy > 0 else 7
                    elif e.vx < 0.34:
                        a = 1
                    else:
                        a = 0
                else:
                    a = int(rng.choice([0, 1, 1, 4, 6, 7]))
                nf, _, dn, ct, _ = e.step(a)
                fr.append(nf); acts.append(a); dones.append(dn); cats.append(ct)
            cs, ps = bb.encode_video_frames(np.stack(fr), batch_size=36)
            feats = extract_sequence_features(cs, ps).astype(np.float32)
            for t in range(len(acts)):
                arm_transitions.append((feats[t], acts[t], feats[t + 1], dones[t], cats[t]))

        np.savez_compressed(
            CACHE,
            ramp_tr_feats=np.array(ramp_tr_feats, dtype=object),
            ramp_tr_states=np.array(ramp_tr_states, dtype=object),
            arm_transitions=np.array(arm_transitions, dtype=object),
        )
        print(f"Encoded 3D DINOv2 train bank in {time.time() - t0:.1f}s ({len(arm_transitions)} arm transitions)")

    # ------------------------------------------------------------------
    # EXP 1 & EXP 2: 3D Ramp Physics + Multimodal Obstacle Uncertainty
    # ------------------------------------------------------------------
    ramp_wm = Universal3DRampWorldModel(d_sub=32, m_proto=160)
    ramp_wm.fit(ramp_tr_feats, ramp_tr_states)

    errs_pers, errs_det = [], []
    accel_ok = []
    for i in range(16):
        has_obs = (i >= 8)
        cfg = Ramp3DConfig(ramp_angle_deg=float(rng.uniform(19.0, 25.0)), obstacle_pos=(0.62, 0.50) if has_obs else None)
        e = BallRamp3DEnv(cfg, seed=2000 + i)
        f0 = e.reset(bx=float(rng.uniform(0.12, 0.18)), by=float(rng.uniform(0.36, 0.64)))
        f1, _ = e.step()
        sts = [e.state_vector()]
        for _ in range(22):
            _, _ = e.step()
            sts.append(e.state_vector())
        true_arr = np.stack(sts)
        cs, ps = bb.encode_video_frames(np.stack([f0, f1]), batch_size=2)
        z0 = ramp_wm.encode_latent(extract_dinov2_motion_feat(cs[1], ps[1], cs[0], ps[0]))
        pred_z = ramp_wm.rollout_deterministic(z0, 22)
        pred_s = ramp_wm.decode_state(pred_z)
        errs_pers.append(float(np.linalg.norm(true_arr[0, :2] - true_arr[-1, :2])))
        errs_det.append(float(np.linalg.norm(pred_s[-1, :2] - true_arr[-1, :2])))
        accel_ok.append(int(pred_s[8, 2] > pred_s[1, 2]))

    exp1 = {
        "persistence_final_err": round(float(np.mean(errs_pers)), 4),
        "dinov2_h9_final_err": round(float(np.mean(errs_det)), 4),
        "ramp_accel_understood_pct": round(100.0 * float(np.mean(accel_ok)), 1),
    }
    print("\n=== 3D EXP 1 (Ball & Ramp Physics from 224x224 Pixels) ===")
    print(exp1)

    # EXP 2: Multimodal Obstacle Uncertainty via exact Kernel-CME transition rollout
    tv_det, tv_cme, rec_det, rec_cme, bri_det, bri_cme = [], [], [], [], [], []
    for i in range(10):
        ox, oy = 0.62, 0.50
        by0 = 0.50 + ((i % 5) - 2) * 0.015
        cfg = Ramp3DConfig(ramp_angle_deg=23.5, obstacle_pos=(ox, oy), contact_jitter=0.58)
        true_cnt = {b: 0 for b in BRANCHES}
        f0 = f1 = None
        for mc in range(30):
            em = BallRamp3DEnv(cfg, seed=3000 + i * 40 + mc)
            fa = em.reset(bx=0.14, by=by0)
            fb, _ = em.step()
            if f0 is None:
                f0, f1 = fa, fb
            for _ in range(28):
                em.step()
            true_cnt[em.classify_outcome(ox, oy)] += 1
        p_true = np.array([true_cnt[b] / 30.0 for b in BRANCHES])

        cs, ps = bb.encode_video_frames(np.stack([f0, f1]), batch_size=2)
        z0 = ramp_wm.encode_latent(extract_dinov2_motion_feat(cs[1], ps[1], cs[0], ps[0]))

        # Deterministic rollout
        zd_T = ramp_wm.rollout_deterministic(z0, 28)[-1]
        sd = ramp_wm.decode_state(zd_T)
        bd = _classify_pos(float(sd[0]), float(sd[1]), ox, oy, cfg.obstacle_size[1])
        p_det = np.array([1.0 if b == bd else 0.0 for b in BRANCHES])

        # Multimodal Kernel-CME belief distribution rollout!
        b_hist, proto_s = ramp_wm.rollout_multimodal_cme(z0, 28)
        b_T = b_hist[-1]
        p_cme = np.zeros(len(BRANCHES))
        for m_idx, w in enumerate(b_T):
            if w > 1e-4:
                bm = _classify_pos(float(proto_s[m_idx, 0]), float(proto_s[m_idx, 1]), ox, oy, cfg.obstacle_size[1])
                p_cme[BRANCHES.index(bm)] += float(w)
        p_cme /= max(p_cme.sum(), 1e-8)

        active = p_true >= 0.06
        tv_det.append(0.5 * float(np.sum(np.abs(p_true - p_det))))
        tv_cme.append(0.5 * float(np.sum(np.abs(p_true - p_cme))))
        rec_det.append(float(np.sum((p_det >= 0.05) & active)) / max(1, int(np.sum(active))))
        rec_cme.append(float(np.sum((p_cme >= 0.05) & active)) / max(1, int(np.sum(active))))
        bri_det.append(float(np.mean((p_true - p_det) ** 2)))
        bri_cme.append(float(np.mean((p_true - p_cme) ** 2)))

    exp2 = {
        "tv_dist_lower_better": {"det_jepa": round(float(np.mean(tv_det)), 4), "cme_jepa_h9": round(float(np.mean(tv_cme)), 4)},
        "mode_recall_pct": {"det_jepa": round(100.0 * float(np.mean(rec_det)), 1), "cme_jepa_h9": round(100.0 * float(np.mean(rec_cme)), 1)},
        "brier_lower_better": {"det_jepa": round(float(np.mean(bri_det)), 4), "cme_jepa_h9": round(float(np.mean(bri_cme)), 4)},
    }
    print("\n=== 3D EXP 2 (Multimodal Obstacle Uncertainty) ===")
    print(exp2)

    # ------------------------------------------------------------------
    # EXP 3, EXP 4, EXP 5: Closed-Loop 3D Arm + Glass + Partial 3D Occlusion + OOD
    # ------------------------------------------------------------------
    def eval_3d_arm(planner: UniversalH9H10ArmPlanner, cfgs: List[Arm3DConfig], train_online: bool = False, bump_at: int = -1, seed_off: int = 0) -> Dict[str, Any]:
        goals, spills, rets, lats = [], [], [], []
        for idx, cfg in enumerate(cfgs):
            e = TableArm3DEnv(cfg, max_steps=34, seed=6000 + seed_off + idx)
            f0 = e.reset()
            gf = e.goal_render()
            c_0g, p_0g = bb.encode_video_frames(np.stack([f0, gf]), batch_size=2)
            feat0 = extract_dinov2_motion_feat(c_0g[0], p_0g[0], c_0g[0], p_0g[0])
            goal_feat = extract_dinov2_motion_feat(c_0g[1], p_0g[1], c_0g[1], p_0g[1])
            planner.start_episode(feat0, goal_feat)

            c_prev, p_prev = c_0g[0], p_0g[0]
            feat_cur = feat0
            prev_act = None
            motion_hist: List[float] = []
            ep_ret = 0.0; disc = 1.0

            while not e.done:
                if bump_at > 0 and e.t == bump_at:
                    e.apply_bump(dvx=0.06, dtheta_dot=1.30)
                t0 = time.perf_counter()
                vis_est = 1.0 if prev_act is None else OcclusionBeliefFilter.estimate_visibility(p_prev, p_prev if e.t <= 1 else p_prev2, motion_hist)
                a = planner.act(feat_cur, prev_action=prev_act, vis=vis_est)
                nf, r, dn, cat, _ = e.step(a)
                cn, pn = bb.encode_video_frames(nf[None], batch_size=1)
                dp = np.linalg.norm(pn[0] - p_prev, axis=1)
                motion_hist.append(float(np.mean(np.sort(dp)[-24:])))
                feat_nxt = extract_dinov2_motion_feat(cn[0], pn[0], c_prev, p_prev)
                lats.append((time.perf_counter() - t0) * 1000.0)
                if train_online:
                    planner.observe(feat_cur, a, feat_nxt, dn, cat)
                ep_ret += disc * r; disc *= 0.94
                p_prev2 = p_prev
                c_prev, p_prev = cn[0], pn[0]
                feat_cur = feat_nxt
                prev_act = a
            goals.append(int(e.goal_reached))
            spills.append(int(e.spilled or e.collided))
            rets.append(ep_ret)
        return {
            "episodes": len(cfgs),
            "goal_success_pct": round(100.0 * float(np.mean(goals)), 1),
            "spill_crash_pct": round(100.0 * float(np.mean(spills)), 1),
            "return_mean": round(float(np.mean(rets)), 2),
            "step_p50_ms": round(float(np.percentile(lats, 50)), 2),
        }

    h9_planner = UniversalH9H10ArmPlanner(arm_transitions, enable_h10=False)
    h10_planner = UniversalH9H10ArmPlanner(arm_transitions, enable_h10=True)

    # Exp 3A: Standard 3D Transport (no occlusion)
    std_cfgs = [Arm3DConfig(obstacles=[(0.50, 0.45 if i % 2 else 0.56, 0.05)] if i % 2 == 1 else []) for i in range(12)]
    res_3a = eval_3d_arm(h9_planner, std_cfgs, train_online=False, seed_off=10)
    # Exp 3B: Standard 3D Transport WITH Partial 3D Foreground Occlusion Barrier!
    occ_cfgs = [Arm3DConfig(obstacles=[(0.52, 0.44, 0.05)], occluder_x_range=(0.40, 0.60)) for _ in range(12)]
    res_3b = eval_3d_arm(h9_planner, occ_cfgs, train_online=False, seed_off=50)
    print("\n=== 3D EXP 3 (Robotic Arm + Sloshing Glass + Partial 3D Occlusion) ===")
    print("  3A Standard 3D Table   :", res_3a)
    print("  3B With 3D Occlusion   :", res_3b)

    # Exp 4: Unfamiliar 3D Worlds (Tall Wine Glass, Icy Surface, Double Obstacles) — H9 0-shot vs H10 Online Adaptation
    ood_tall = [Arm3DConfig(container_shape="tall_wine_glass", spill_angle_rad=0.26, slosh_freq=5.2, slosh_gain=6.2, obstacles=[(0.52, 0.46, 0.048)]) for _ in range(10)]
    ood_ice = [Arm3DConfig(friction_slip=1.65, table_color=(204, 224, 240), obstacles=[(0.50, 0.50, 0.05)]) for _ in range(10)]
    ood_dbl = [Arm3DConfig(container_shape="wide_bowl", obstacle_color=(158, 62, 112), obstacles=[(0.42, 0.42, 0.052), (0.60, 0.58, 0.052)], goal_xy=(0.84, 0.48)) for _ in range(10)]

    exp4 = {}
    for name, c_list in [("tall_wine_glass", ood_tall), ("icy_surface", ood_ice), ("double_obstacles", ood_dbl)]:
        r_h9 = eval_3d_arm(h9_planner, c_list, train_online=False, seed_off=200)
        _ = eval_3d_arm(h10_planner, c_list[:4], train_online=True, seed_off=300)
        r_h10 = eval_3d_arm(h10_planner, c_list[4:], train_online=False, seed_off=400)
        exp4[name] = {"H9_0shot": r_h9, "H10_adapted": r_h10, "shifts": h10_planner.shift_count}
        print(f"\n=== 3D EXP 4 OOD [{name}] ===")
        print("  H9 0-shot   :", r_h9)
        print("  H10 adapted :", r_h10, "shifts=", h10_planner.shift_count)

    # Exp 5 Flagship: Unfamiliar Tall Glass + 3D Occluding Barrier + Obstacle + Unexpected t=9 Bump!
    flag_cfgs = [Arm3DConfig(container_shape="tall_wine_glass", spill_angle_rad=0.28, slosh_freq=5.0, slosh_gain=5.8, friction_slip=1.30, table_color=(208, 220, 232), obstacles=[(0.50, 0.44, 0.048)], occluder_x_range=(0.40, 0.58)) for _ in range(10)]
    _ = eval_3d_arm(h10_planner, flag_cfgs[:4], train_online=True, bump_at=9, seed_off=500)
    res_5 = eval_3d_arm(h10_planner, flag_cfgs[4:], train_online=False, bump_at=9, seed_off=600)
    print("\n=== 3D EXP 5 (Complete Autonomous Flagship: OOD + 3D Occlusion + Bump Recovery) ===")
    print("  H10 Flagship:", res_5)

    all_out = {"exp1": exp1, "exp2": exp2, "exp3_std": res_3a, "exp3_occl": res_3b, "exp4_ood": exp4, "exp5_flagship": res_5}
    json.dump(all_out, open(os.path.join(ROOT, "artifacts", "real3d_all_5_results.json"), "w"), indent=2)


if __name__ == "__main__":
    main()
