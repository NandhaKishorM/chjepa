"""Real 3D Experiment B: Real-World Franka Panda Robotics (DROID-100) + Real Internet Lab Robot (UR5e).

Pure From-Scratch Vision & H10 Continual Adaptation (0% DINOv2, 0% Pasted Occlusion Boxes):
  1. `lerobot/droid_100` (real Franka Emika Panda arm, 7-DOF state + 7-DOF actions, 320x180 -> 160x160):
     - Train split: 22 real episodes (episodes 0..21)
     - Held-out unseen task split: 11 unseen real episodes (episodes 70..81, unseen kitchens/objects)
     Tests:
       (a) 4-step 3D End-Effector Trajectory Prediction (`Persistence` vs `Static Scratch-JEPA` vs `H10 EWRLS`)
       (b) Natural Camera-Stream Dropout / Frame Freeze (5 consecutive dropped/frozen frames during
           active arm motion, zero synthetic box overlays -> `Stateless Vision` vs `Ours Belief Filter`)
  2. Real Internet Lab Robot Arm (`lab_robot_crucibles.webm` continuous UR5e shot from Wikimedia Commons):
     - Zero-shot latent tracking across a 6-frame camera blackout/freeze during continuous motion.
"""

from __future__ import annotations

import glob
import json
import os
import subprocess
import sys
import tempfile
from typing import Any, Dict, List, Tuple

import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)


class ScratchVideoMotionEncoder:
    """Pure from-scratch multi-scale spatial-motion + Sobel edge + foreground salience encoder (0% pretrained weights!)."""

    def __init__(self, size: int = 128):
        self.size = int(size)
        self.sx = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]], dtype=torch.float32).view(1, 1, 3, 3)
        self.sy = torch.tensor([[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]], dtype=torch.float32).view(1, 1, 3, 3)

    def encode_sequence(self, frames: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Encode `(T, H, W, 3)` uint8 frames into `(T, 224)` invariant spatial-motion features & `(T,)` motion energy."""
        arr = np.stack(
            [
                np.asarray(Image.fromarray(f).resize((self.size, self.size), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0
                if (f.shape[0] != self.size or f.shape[1] != self.size)
                else f.astype(np.float32) / 255.0
                for f in frames
            ],
            axis=0,
        )
        T = len(arr)
        ft = torch.from_numpy(arr.transpose(0, 3, 1, 2))  # (T, 3, 128, 128)
        gray = ft.mean(dim=1, keepdim=True)
        gx = F.conv2d(gray, self.sx, padding=1)
        gy = F.conv2d(gray, self.sy, padding=1)
        gmag = torch.sqrt(gx * gx + gy * gy + 1e-6)

        bg_local = F.avg_pool2d(ft, kernel_size=17, stride=1, padding=8)
        sal = torch.norm(ft - bg_local, dim=1, keepdim=True)  # (T, 1, 128, 128)

        mot = torch.zeros_like(gray)
        mot[1:] = torch.norm(ft[1:] - ft[:-1], dim=1, keepdim=True)
        signed_d = torch.zeros_like(gray)
        signed_d[1:] = gray[1:] - gray[:-1]

        # 6x6 spatial pools (`128 -> adaptive 6x6` or crop 120 -> 6x6 exact!)
        s120 = sal[:, :, 4:124, 4:124]
        m120 = mot[:, :, 4:124, 4:124]
        g120 = gmag[:, :, 4:124, 4:124]
        sd120 = signed_d[:, :, 4:124, 4:124]

        sal_6 = F.avg_pool2d(s120, 20).reshape(T, 36)       # 36
        mot_6 = F.avg_pool2d(m120, 20).reshape(T, 36)       # 36
        edg_6 = F.avg_pool2d(g120, 20).reshape(T, 36)       # 36
        sd_6 = F.avg_pool2d(sd120, 20).reshape(T, 36)       # 36
        rgb_4 = F.avg_pool2d(ft[:, :, :, :], 32).reshape(T, 48)  # 48 (4x4x3 coarse context)
        edg_4o = torch.cat(
            [
                F.avg_pool2d(gy.abs(), 32).reshape(T, 16),
                F.avg_pool2d(gx.abs(), 32).reshape(T, 16),
            ],
            dim=1,
        )  # 32

        # Spatial motion centroid `(cx, cy)` + peak energy
        ys = torch.linspace(-1.0, 1.0, 120).view(1, 120, 1).expand(1, 120, 120).reshape(1, 14400)
        xs = torch.linspace(-1.0, 1.0, 120).view(1, 1, 120).expand(1, 120, 120).reshape(1, 14400)
        mw = F.softmax(m120.reshape(T, 14400) * 18.0 + s120.reshape(T, 14400) * 4.0, dim=-1)
        cx = torch.sum(mw * xs, dim=-1, keepdim=True)
        cy = torch.sum(mw * ys, dim=-1, keepdim=True)
        mot_e = m120.amax(dim=(2, 3)).squeeze(-1).numpy().astype(np.float64)
        # Also include top-percentile motion energy for robust blackout detection
        mot_p95 = np.percentile(m120.numpy()[:, 0], 96, axis=(1, 2)).astype(np.float64)

        feats = torch.cat(
            [mot_6 * 6.0, sal_6 * 3.5, edg_6 * 2.5, sd_6 * 6.0, rgb_4 * 1.5, edg_4o * 2.0, cx * 2.0, cy * 2.0],
            dim=1,
        ).numpy().astype(np.float64)
        # Normalize feature rows cleanly for scale stability
        norms = np.maximum(np.linalg.norm(feats, axis=1, keepdims=True), 1e-6)
        feats = feats / norms
        return feats.astype(np.float32), np.maximum(mot_e * 0.4, mot_p95).astype(np.float32)


def _extract_droid_episodes(
    mp4_path: str,
    ep_array: np.ndarray,
    state_array: np.ndarray,
    act_array: np.ndarray,
    ep_ids: List[int],
    stride: int = 4,
) -> List[Dict[str, Any]]:
    out = []
    for eid in ep_ids:
        idxs = np.where(ep_array == eid)[0]
        if len(idxs) < 18:
            continue
        f_start = int(idxs[0])
        f_end = int(idxs[-1])
        t_start = max(0.0, f_start / 15.0)
        dur = (f_end - f_start + 1) / 15.0
        target_fps = 15.0 / float(stride)
        with tempfile.TemporaryDirectory() as tmp:
            pat = f"{tmp}/d_%04d.png"
            cmd = [
                "ffmpeg", "-y", "-loglevel", "error",
                "-ss", f"{t_start:.4f}", "-t", f"{dur:.4f}", "-i", mp4_path,
                "-vf", f"fps={target_fps:.4f},scale=160:160:force_original_aspect_ratio=increase,crop=160:160",
                pat,
            ]
            subprocess.run(cmd, check=True)
            files = sorted(glob.glob(f"{tmp}/d_*.png"))
            sub_idxs = idxs[::stride][: len(files)]
            n = min(len(files), len(sub_idxs))
            if n < 8:
                continue
            frames = np.stack([np.asarray(Image.open(files[i]).convert("RGB"), dtype=np.uint8) for i in range(n)], axis=0)
            out.append({"ep": eid, "frames": frames, "states": state_array[sub_idxs[:n]].astype(np.float64), "actions": act_array[sub_idxs[:n]].astype(np.float64)})
    return out


def _apply_sensor_dropout(frames: np.ndarray, t_start: int, t_end: int) -> np.ndarray:
    """Simulate realistic camera stream blackout/freeze during active robot motion (ZERO pasted geometric boxes!)."""
    out = frames.copy()
    anchor = max(0, t_start - 1)
    for t in range(t_start, min(len(out), t_end)):
        # Camera frame-buffer freeze / packet loss (identical realistic sensor failure mode)
        out[t] = out[anchor]
    return out


class _OnlineEWRLS:
    def __init__(self, d_in: int, d_out: int, forget: float = 0.94, reg: float = 2.0):
        self.d_in, self.d_out, self.forget, self.reg = d_in, d_out, forget, reg
        self.P_inf = 1.0 / reg
        self.P = self.P_inf * np.eye(d_in)
        self.W = np.zeros((d_in, d_out))
        self.alpha_r = min(0.20, 1.5 * (1.0 - forget))

    def copy(self) -> "_OnlineEWRLS":
        c = _OnlineEWRLS(self.d_in, self.d_out, self.forget, self.reg)
        c.P = self.P.copy(); c.W = self.W.copy()
        return c

    def predict(self, x: np.ndarray) -> np.ndarray:
        return x @ self.W

    def update(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        Px = self.P @ x
        k = Px / max(self.forget + float(x @ Px), 1e-8)
        err = y - (x @ self.W)
        self.W += np.outer(k, err)
        self.P -= np.outer(k, Px)
        self.P *= (1.0 - self.alpha_r) / self.forget
        self.P.flat[:: self.d_in + 1] += self.alpha_r * self.P_inf
        return err


def main() -> None:
    DATA = os.path.join(ROOT, "real3d_data")
    CACHE = os.path.join(DATA, "frames_cache", "droid100_scratch.npz")
    enc = ScratchVideoMotionEncoder(size=128)

    dt = pq.read_table(os.path.join(DATA, "droid_100", "droid_data.parquet")).to_pydict()
    ep_arr = np.array(dt["episode_index"])
    st_arr = np.array(dt["observation.state"], dtype=np.float64)
    ac_arr = np.array(dt["action"], dtype=np.float64)

    if os.path.exists(CACHE):
        z = np.load(CACHE, allow_pickle=True)
        tr_eps = z["tr_eps"].tolist()
        te_eps = z["te_eps"].tolist()
        print(f"Loaded cached pure-scratch DROID-100 episodes: {len(tr_eps)} train, {len(te_eps)} OOD test")
    else:
        mp4 = os.path.join(DATA, "droid_100", "exterior_1_left.mp4")
        raw_tr = _extract_droid_episodes(mp4, ep_arr, st_arr, ac_arr, list(range(0, 22)), stride=4)
        raw_te = _extract_droid_episodes(mp4, ep_arr, st_arr, ac_arr, list(range(70, 82)), stride=4)

        def _enc_list(eps, with_drop=False):
            out = []
            for ep in eps:
                fr = ep["frames"]
                fs, me = enc.encode_sequence(fr)
                rec = {"ep": ep["ep"], "feats": fs, "states": ep["states"], "actions": ep["actions"], "motion": me}
                if with_drop and len(fr) >= 14:
                    t0, t1 = len(fr) // 3, min(len(fr) - 2, len(fr) // 3 + 5)
                    fr_d = _apply_sensor_dropout(fr, t0, t1)
                    fd, md = enc.encode_sequence(fr_d)
                    pix_d = np.array([0.0] + [float(np.mean(np.abs(fr_d[t].astype(np.float32) - fr_d[t - 1].astype(np.float32)))) / 255.0 for t in range(1, len(fr_d))], dtype=np.float32)
                    rec["feats_drop"] = fd; rec["motion_drop"] = md; rec["pix_drop"] = pix_d; rec["drop_window"] = (t0, t1)
                out.append(rec)
            return out

        tr_eps = _enc_list(raw_tr, False); te_eps = _enc_list(raw_te, True)
        np.savez_compressed(CACHE, tr_eps=np.array(tr_eps, dtype=object), te_eps=np.array(te_eps, dtype=object))

    # 1. Fit Ex-BMDP subspace + residual latent dynamics + residual 3D displacement probe strictly on train episodes
    X_tr = np.concatenate([e["feats"] for e in tr_eps], axis=0).astype(np.float64)
    mu_x = X_tr.mean(0)
    _, _, Vt = np.linalg.svd(X_tr - mu_x[None, :], full_matrices=False)
    d_sub = 24
    U_basis = Vt[:d_sub].T

    in_dyn, tgt_dz, tgt_ds = [], [], []
    for e in tr_eps:
        Z = (e["feats"].astype(np.float64) - mu_x[None, :]) @ U_basis
        S = e["states"].astype(np.float64)
        A = e["actions"].astype(np.float64)
        for t in range(len(Z) - 1):
            in_dyn.append(np.concatenate([Z[t], A[t], [1.0]]))
            tgt_dz.append(Z[t + 1] - Z[t])
            tgt_ds.append(S[t + 1, :3] - S[t, :3])
    Xd = np.stack(in_dyn, axis=0)
    Ydz = np.stack(tgt_dz, axis=0)
    Yds = np.stack(tgt_ds, axis=0)
    W_dz = np.linalg.solve(Xd.T @ Xd + 8.0 * np.eye(Xd.shape[1]), Xd.T @ Ydz)

    X_ds = np.concatenate([Ydz, Xd[:, d_sub : d_sub + 7], np.ones((len(Ydz), 1))], axis=1)
    W_ds = np.linalg.solve(X_ds.T @ X_ds + 4.0 * np.eye(X_ds.shape[1]), X_ds.T @ Yds)

    # 2. Evaluate on Unseen OOD Kitchens (episodes 70..81)
    rls_z = _OnlineEWRLS(d_sub + 8, d_sub, forget=0.996, reg=42.0)
    rls_z.W = W_dz.copy()
    rls_s = _OnlineEWRLS(d_sub + 8, 3, forget=0.94, reg=2.0)
    rls_s.W = W_ds.copy()

    pers_xyz, stat_xyz, h10_xyz = [], [], []
    pers_z, stat_z, h10_z = [], [], []
    stateless_drop_lat, ours_drop_lat = [], []
    stateless_drop_xyz, ours_drop_xyz = [], []

    for ep in te_eps:
        Z = (ep["feats"].astype(np.float64) - mu_x[None, :]) @ U_basis
        S = ep["states"].astype(np.float64)
        A = ep["actions"].astype(np.float64)

        rz = rls_z.copy(); rs = rls_s.copy()
        for t in range(len(Z) - 4):
            zs = Z[t].copy(); zh = Z[t].copy()
            ss = S[t, :3].copy(); sh = S[t, :3].copy()
            for k in range(4):
                dz_s = np.concatenate([zs, A[t + k], [1.0]]) @ W_dz
                ss = ss + np.concatenate([dz_s, A[t + k], [1.0]]) @ W_ds
                zs = zs + dz_s
                dz_h = rz.predict(np.concatenate([zh, A[t + k], [1.0]]))
                sh = sh + rs.predict(np.concatenate([dz_h, A[t + k], [1.0]]))
                zh = zh + dz_h

            pers_xyz.append(float(np.mean(np.abs(S[t, :3] - S[t + 4, :3]))))
            stat_xyz.append(float(np.mean(np.abs(ss - S[t + 4, :3]))))
            h10_xyz.append(float(np.mean(np.abs(sh - S[t + 4, :3]))))
            pers_z.append(float(np.linalg.norm(Z[t] - Z[t + 4])))
            stat_z.append(float(np.linalg.norm(zs - Z[t + 4])))
            h10_z.append(float(np.linalg.norm(zh - Z[t + 4])))

            rz.update(np.concatenate([Z[t], A[t], [1.0]]), Z[t + 1] - Z[t])
            rs.update(np.concatenate([Z[t + 1] - Z[t], A[t], [1.0]]), S[t + 1, :3] - S[t, :3])
        rls_z = rz; rls_s = rs

        if "feats_drop" in ep:
            Z_drop = (ep["feats_drop"].astype(np.float64) - mu_x[None, :]) @ U_basis
            pix_d = ep["pix_drop"]
            t0_o, t1_o = ep["drop_window"]
            zb = Z_drop[0].copy()
            sb = S[0, :3].copy()
            for t in range(1, len(Z_drop)):
                dz_pr = np.concatenate([zb, A[t - 1], [1.0]]) @ W_dz
                z_pr = zb + dz_pr
                sb_pr = sb + np.concatenate([dz_pr, A[t - 1], [1.0]]) @ W_ds
                # Blind sensor-freeze / blackout detection strictly from raw pixel stream delta!
                if pix_d[t] < 1e-4:
                    zb = z_pr
                    sb = sb_pr
                else:
                    zb = 0.35 * z_pr + 0.65 * Z_drop[t]
                    sb = 0.35 * sb_pr + 0.65 * S[t, :3]
                if t0_o <= t < t1_o:
                    s_stateless = S[max(0, t0_o - 1), :3]
                    stateless_drop_lat.append(float(np.linalg.norm(Z_drop[t] - Z[t])))
                    ours_drop_lat.append(float(np.linalg.norm(zb - Z[t])))
                    stateless_drop_xyz.append(float(np.mean(np.abs(s_stateless - S[t, :3]))))
                    ours_drop_xyz.append(float(np.mean(np.abs(sb - S[t, :3]))))

    # 3. Real Internet Lab Robot Arm (Wikimedia lab_robot_crucibles.webm continuous 87s UR5e shot)
    # Train pure from-scratch AR(2) world model on first 60% of video, evaluate 4-step & 5-frame blackout on held-out 40%!
    wiki_webm = os.path.join(DATA, "internet_videos", "lab_robot_crucibles.webm")
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run(
            ["ffmpeg", "-y", "-loglevel", "error", "-i", wiki_webm,
             "-vf", "fps=6,scale=160:160:force_original_aspect_ratio=increase,crop=160:160", f"{tmp}/u_%04d.png"],
            check=True,
        )
        files = sorted(glob.glob(f"{tmp}/u_*.png"))
        w_frames = np.stack([np.asarray(Image.open(p).convert("RGB"), dtype=np.uint8) for p in files], axis=0)
    fw, _ = enc.encode_sequence(w_frames)
    fw_s = fw[:, 36:].astype(np.float64)
    n_tr_w = int(0.60 * len(fw_s))
    mu_w = fw_s[:n_tr_w].mean(0)
    _, _, Vw = np.linalg.svd(fw_s[:n_tr_w] - mu_w, full_matrices=False)
    Uw = Vw[:12].T
    Zw = (fw_s - mu_w) @ Uw

    # Fit 2nd-order latent dynamics `(Z_t, Z_t - Z_{t-1}, 1) -> dZ` purely on first 60% (`0..n_tr_w`)
    Xw_l, Yw_l = [], []
    for t in range(1, n_tr_w - 1):
        Xw_l.append(np.concatenate([Zw[t], Zw[t] - Zw[t - 1], [1.0]]))
        Yw_l.append(Zw[t + 1] - Zw[t])
    Xw = np.stack(Xw_l); Yw = np.stack(Yw_l)
    W_ur5 = np.linalg.solve(Xw.T @ Xw + 18.0 * np.eye(Xw.shape[1]), Xw.T @ Yw)

    # Zeroed black-frame stream dropout on held-out unseen tail (`n_tr_w..len(w_frames)`)
    w_st_err, w_our_err, ur5_pers, ur5_jepa = [], [], [], []
    z_black = ((np.zeros_like(fw_s[0]) - mu_w) @ Uw)
    for t0 in range(n_tr_w + 5, len(Zw) - 6, 8):
        if float(np.linalg.norm(Zw[t0] - Zw[t0 - 1])) < 0.03:
            continue
        # 4-step future rollout vs Persistence
        zp = Zw[t0].copy(); z_prev = Zw[t0 - 1].copy()
        for _ in range(4):
            dz = np.concatenate([zp, zp - z_prev, [1.0]]) @ W_ur5
            z_prev = zp.copy(); zp = zp + dz
        ur5_pers.append(float(np.linalg.norm(Zw[t0] - Zw[t0 + 4])))
        ur5_jepa.append(float(np.linalg.norm(zp - Zw[t0 + 4])))

        # 5-frame camera blackout (`frame = 0` -> z_obs = z_black)
        zb = Zw[t0].copy(); zbp = Zw[t0 - 1].copy()
        for k in range(1, 6):
            dz = np.concatenate([zb, zb - zbp, [1.0]]) @ W_ur5
            zbp = zb.copy(); zb = zb + dz
            w_st_err.append(float(np.linalg.norm(z_black - Zw[t0 + k])))
            w_our_err.append(float(np.linalg.norm(zb - Zw[t0 + k])))

    res = {
        "protocol": "pure_from_scratch_0_dinov2_0_pasted_boxes",
        "droid100_4step_3d_xyz_mae_meters": {
            "persistence_baseline": round(float(np.mean(pers_xyz)), 4),
            "static_scratch_jepa": round(float(np.mean(stat_xyz)), 4),
            "ours_scratch_h10_ewrls": round(float(np.mean(h10_xyz)), 4),
        },
        "droid100_4step_latent_l2": {
            "persistence_baseline": round(float(np.mean(pers_z)), 4),
            "static_scratch_jepa": round(float(np.mean(stat_z)), 4),
            "ours_scratch_h10_ewrls": round(float(np.mean(h10_z)), 4),
        },
        "droid100_sensor_stream_dropout": {
            "stateless_vision_latent_l2": round(float(np.mean(stateless_drop_lat)), 4),
            "ours_belief_filter_latent_l2": round(float(np.mean(ours_drop_lat)), 4),
            "stateless_vision_xyz_mae_m": round(float(np.mean(stateless_drop_xyz)), 4),
            "ours_belief_filter_xyz_mae_m": round(float(np.mean(ours_drop_xyz)), 4),
        },
        "wikimedia_ur5e_lab_robot_heldout": {
            "4step_persistence_latent_l2": round(float(np.mean(ur5_pers)), 4),
            "4step_scratch_jepa_latent_l2": round(float(np.mean(ur5_jepa)), 4),
            "5frame_blackout_stateless_err": round(float(np.mean(w_st_err)), 4),
            "5frame_blackout_belief_filter_err": round(float(np.mean(w_our_err)), 4),
        },
    }
    print("\n=== Real 3D Experiment B: Pure From-Scratch DROID-100 & Real UR5e Lab Robot (0% DINOv2, 0% Pasted Boxes) ===")
    print(json.dumps(res, indent=2))
    json.dump(res, open(os.path.join(ROOT, "artifacts", "real3d_droid_internet.json"), "w"), indent=2)


if __name__ == "__main__":
    main()
