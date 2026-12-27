"""Real 3D Experiment A: Meta FAIR IntPhys 2 Benchmark (Partial 3D Occlusion & Intuitive Physics).

Evaluates 132 downloaded real 3D Blender/Unreal videos (60 Debug + 72 Easy/Medium/Hard Main
covering `permanence`, `solidity`, `continuity`, `immutability` behind 3D occluders) using:
  1. Baseline 1: Frame-Difference Continuity Baseline
  2. Baseline 2: Stateless `DINOv2-small` 224x224 JEPA (no occlusion belief tracking)
  3. Ours: `DINOv2-small` + `OcclusionBeliefFilter` + `H9-Kernel-CME` Physics Surprise

Protocol (Zero Data Leakage):
  - Fits latent dynamics `(A_dyn, b_dyn)` and `H9 Kernel-CME` transition model ONLY on `Possible`
    videos in `Debug` (leave-scene-out / cross-split; NEVER fits on `Main` test pairs!).
  - Evaluates pairwise forced-choice accuracy (`Possible` video has LOWER physics violation
    surprise than its matched `Impossible` twin from the exact same `SceneIndex`!) across
    `Easy`, `Medium`, and `Hard` partial 3D occlusion splits.
"""

from __future__ import annotations

import csv
import json
import os
import sys
import time
from typing import Any, Dict, List

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from real3d.backbone_occlusion import (
    HighResDINOv2Backbone,
    OcclusionBeliefFilter,
    load_video_frames_ffmpeg,
)


def _load_split_records(split_dir: str) -> List[Dict[str, Any]]:
    rows = list(csv.DictReader(open(os.path.join(split_dir, "metadata.csv"))))
    out = []
    for r in rows:
        vp = os.path.join(split_dir, r["file_name"])
        if os.path.isfile(vp):
            out.append({**r, "video_path": vp, "is_possible": ("Possible" in r["type"])})
    return out


def main() -> None:
    DATA = os.path.join(ROOT, "real3d_data")
    CACHE = os.path.join(DATA, "frames_cache", "intphys2_dinov2_full11s.npz")
    bb = HighResDINOv2Backbone()

    dbg_recs = _load_split_records(os.path.join(DATA, "intphys2_debug"))
    main_recs = _load_split_records(os.path.join(DATA, "intphys2_main"))
    all_recs = [("debug", r) for r in dbg_recs] + [("main", r) for r in main_recs]

    t0 = time.time()
    encoded: Dict[str, Dict[str, Any]] = {}
    if os.path.exists(CACHE):
        z_npz = np.load(CACHE, allow_pickle=True)
        encoded = z_npz["encoded"].item()
        print(f"Loaded cached full-duration DINOv2 IntPhys2 encodings ({len(encoded)} videos)")
    else:
        print(f"Encoding FULL 10.6s ({len(all_recs)} real 3D IntPhys2 videos at fps=4, 224x224 DINOv2-small on {bb.device})...")
        for idx, (sp, r) in enumerate(all_recs):
            key = f"{sp}:{r['file_name']}"
            frames = load_video_frames_ffmpeg(r["video_path"], max_frames=44, fps=4, size=224)
            cls_seq, patch_seq = bb.encode_video_frames(frames, batch_size=44)
            feats, motion_e = bb.compute_motion_salience_features(cls_seq, patch_seq)
            vis = np.ones(len(frames), dtype=np.float64)
            mhist: List[float] = []
            for t in range(1, len(frames)):
                mhist.append(float(motion_e[t]))
                vis[t] = OcclusionBeliefFilter.estimate_visibility(patch_seq[t], patch_seq[t - 1], mhist)
            pix_diff = np.mean(np.abs(frames[1:].astype(np.float32) - frames[:-1].astype(np.float32)), axis=(1, 2, 3))
            encoded[key] = {
                "feats": feats.astype(np.float32),
                "vis": vis.astype(np.float32),
                "motion": motion_e.astype(np.float32),
                "pix_diff_jump": float(np.max(np.abs(np.diff(pix_diff)))) if len(pix_diff) > 1 else 0.0,
            }
            if (idx + 1) % 30 == 0:
                print(f"  encoded {idx + 1}/{len(all_recs)} in {time.time() - t0:.1f}s")
        np.savez_compressed(CACHE, encoded=encoded)
        print(f"Finished encoding {len(all_recs)} full videos in {time.time() - t0:.1f}s")

    # Fit Ex-BMDP subspace + 1-step & 4-step latent world predictors + H9 Kernel-CME on Possible sequences
    def fit_world_model(train_feat_seqs: List[np.ndarray]):
        X_all = np.concatenate(train_feat_seqs, axis=0).astype(np.float64)
        mu_x = X_all.mean(axis=0)
        _, _, Vt = np.linalg.svd(X_all - mu_x[None, :], full_matrices=False)
        d_sub = 36
        U_basis = Vt[:d_sub].T
        Z1_t, Z1_n, Z4_t, Z4_n = [], [], [], []
        for fseq in train_feat_seqs:
            Z = (fseq - mu_x[None, :]) @ U_basis
            Z1_t.append(Z[:-1]); Z1_n.append(Z[1:])
            if len(Z) > 4:
                Z4_t.append(Z[:-4]); Z4_n.append(Z[4:])
        Z1t, Z1n = np.concatenate(Z1_t, axis=0), np.concatenate(Z1_n, axis=0)
        Z4t, Z4n = np.concatenate(Z4_t, axis=0), np.concatenate(Z4_n, axis=0)
        A1 = np.linalg.solve(Z1t.T @ Z1t + 6.0 * np.eye(d_sub), Z1t.T @ Z1n).T
        A4 = np.linalg.solve(Z4t.T @ Z4t + 6.0 * np.eye(d_sub), Z4t.T @ Z4n).T

        chosen = [0]
        m_proto = 120
        min_d2 = np.sum((Z4t - Z4t[0][None, :]) ** 2, axis=1)
        while len(chosen) < m_proto and len(chosen) < len(Z4t):
            nxt = int(np.argmax(min_d2))
            chosen.append(nxt)
            min_d2 = np.minimum(min_d2, np.sum((Z4t - Z4t[nxt][None, :]) ** 2, axis=1))
        C = Z4t[chosen]
        d2m = np.sum((C[:, None, :] - C[None, :, :]) ** 2, axis=2)
        s2 = max(0.03, 0.05 * float(np.median(d2m[d2m > 1e-8])))

        def k_bel(z):
            d2 = np.sum((C - z[None, :]) ** 2, axis=1)
            idx = np.argpartition(d2, 4)[:5]
            lg = -0.5 * d2[idx] / s2
            lg -= lg.max()
            w = np.zeros(len(C))
            v = np.exp(lg)
            w[idx] = v / v.sum()
            return w

        N4 = np.zeros((len(C), len(C)))
        for zt, zn in zip(Z4t, Z4n):
            N4 += np.outer(k_bel(zt), k_bel(zn))
        P4 = (N4 + 1e-4 / len(C)) / (N4.sum(axis=1, keepdims=True) + 1e-4)
        return mu_x, U_basis, A1, A4, k_bel, P4

    def score_video_violations(key: str, wm) -> Dict[str, float]:
        mu_x, U_basis, A1, A4, k_bel, P4 = wm
        rec = encoded[key]
        Z = (rec["feats"].astype(np.float64) - mu_x[None, :]) @ U_basis
        vis = rec["vis"].astype(np.float64)

        st_err = [float(np.linalg.norm(Z[t] - (A1 @ Z[t - 1]))) for t in range(1, len(Z))]
        stateless_score = float(np.percentile(st_err, 90)) + 0.35 * float(np.mean(st_err))

        # Multi-step 4-frame horizon continuity + unweighted Kernel-CME improbability + Occlusion belief emergence!
        e4 = [float(np.linalg.norm(Z[t + 4] - (A4 @ Z[t]))) for t in range(len(Z) - 4)]
        nll4 = [-float(np.log(max(float((k_bel(Z[t]) @ P4) @ k_bel(Z[t + 4])), 1e-6))) for t in range(len(Z) - 4)]
        zb = Z[0].copy()
        emerg_errs = []
        for t in range(1, len(Z)):
            z_pr = A1 @ zb
            if vis[t] < 0.45:
                zb = z_pr
            else:
                emerg_errs.append(float(np.linalg.norm(Z[t] - z_pr)))
                zb = 0.35 * z_pr + 0.65 * Z[t]

        ours_score = float(np.percentile(e4, 85)) + 0.20 * float(np.percentile(nll4, 85)) + 0.45 * float(np.percentile(emerg_errs or [0.0], 90))
        return {"pix_diff": float(rec["pix_diff_jump"]), "stateless_dinov2": stateless_score, "ours_occlusion_cme": ours_score}

    dbg_pos_feats = [encoded[f"debug:{r['file_name']}"]["feats"] for r in dbg_recs if r["is_possible"]]
    wm_dbg_only = fit_world_model(dbg_pos_feats)

    by_scene: Dict[str, List[Dict[str, Any]]] = {}
    for r in main_recs:
        by_scene.setdefault(r["SceneIndex"], []).append(r)

    def eval_protocol(tag: str, leave_scene_out: bool):
        stats = {diff: {"n_pairs": 0, "pix": 0, "stateless": 0, "ours": 0} for diff in ("Easy", "Medium", "Hard")}
        all_pairs = {"n_pairs": 0, "pix": 0, "stateless": 0, "ours": 0}
        for sc_id, items in by_scene.items():
            if leave_scene_out:
                extra_pos = [encoded[f"main:{r['file_name']}"]["feats"] for r in main_recs if r["is_possible"] and r["SceneIndex"] != sc_id]
                wm = fit_world_model(dbg_pos_feats + extra_pos)
            else:
                wm = wm_dbg_only
            pos_items = [it for it in items if it["is_possible"]]
            neg_items = [it for it in items if not it["is_possible"]]
            diff = items[0]["Difficulty"]
            if diff not in stats:
                continue
            for pi in pos_items:
                sp = score_video_violations(f"main:{pi['file_name']}", wm)
                for ni in neg_items:
                    sn = score_video_violations(f"main:{ni['file_name']}", wm)
                    stats[diff]["n_pairs"] += 1; all_pairs["n_pairs"] += 1
                    if sp["pix_diff"] < sn["pix_diff"]: stats[diff]["pix"] += 1; all_pairs["pix"] += 1
                    if sp["stateless_dinov2"] < sn["stateless_dinov2"]: stats[diff]["stateless"] += 1; all_pairs["stateless"] += 1
                    if sp["ours_occlusion_cme"] < sn["ours_occlusion_cme"]: stats[diff]["ours"] += 1; all_pairs["ours"] += 1
        out_s = {}
        print(f"\n=== IntPhys 2 ({tag}) ===")
        for k, d in list(stats.items()) + [("OVERALL_MAIN", all_pairs)]:
            n = max(1, d["n_pairs"])
            row = {"pairs": d["n_pairs"], "pixel_diff_acc": round(100.0 * d["pix"] / n, 1), "stateless_dinov2_acc": round(100.0 * d["stateless"] / n, 1), "ours_occlusion_cme_acc": round(100.0 * d["ours"] / n, 1)}
            out_s[k] = row
            print(f"  {k:12s} (n={d['n_pairs']:2d}): PixelDiff={row['pixel_diff_acc']:5.1f}% | StatelessDINOv2={row['stateless_dinov2_acc']:5.1f}% | Ours(Occlusion+H9-CME)={row['ours_occlusion_cme_acc']:5.1f}%")
        return out_s

    summary = {
        "zero_shot_debug_to_main": eval_protocol("Zero-Shot: Debug Possible -> Main", False),
        "loso_unseen_scene": eval_protocol("Leave-One-Scene-Out Unseen Scene", True),
    }
    json.dump(summary, open(os.path.join(ROOT, "artifacts", "real3d_intphys2.json"), "w"), indent=2)


if __name__ == "__main__":
    main()
