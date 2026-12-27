"""Pure From-Scratch Spatial-Temporal ConvNet JEPA + Camera Compensation + H9-CME + TwinEnergy for IntPhys 2 (fps=8).

Strict Zero-Leakage & Zero-Pretraining Protocol:
  - 0% DINOv2 / ImageNet / pretrained weights.
  - Native `fps=8` (`85` frames per `10.6s` clip) at `80x80` RGB + 2D ego-motion camera stabilization.
  - Trains `ScratchIntPhysEncoder` (`6 -> 32 -> 48 -> 48-d` latent) strictly on `Possible` trajectories
    (ZERO `Impossible` clips ever touched!) using multi-horizon JEPA prediction (`k=1, 2, 4`) +
    Euclidean `VICReg` + local object-salience & oriented-edge spatial preservation.
  - Protocol 1 (`Zero-Shot`): trains ONLY on `Debug` `Possible` clips (`60` clips total -> `30` Possible).
  - Protocol 2 (`Unseen-Scene LOSO`): trains 4 scene-disjoint ConvNet folds (each fold trains ONLY on
    `Debug` `Possible` + `Possible` clips from the other 3 folds; NEVER sees any frame of the test
    scene!), then fits `H9 Kernel-CME + A2/A4/A8 + TwinEnergyJEPA` Leave-One-Scene-Out strictly on
    `Possible` twins.
"""

from __future__ import annotations

import csv
import glob
import json
import math
import os
import subprocess
import sys
import tempfile
import time
from collections import defaultdict
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)


def _load_split_records(split_dir: str) -> List[Dict[str, Any]]:
    rows = list(csv.DictReader(open(os.path.join(split_dir, "metadata.csv"))))
    out = []
    for r in rows:
        vp = os.path.join(split_dir, r["file_name"])
        if os.path.isfile(vp):
            out.append({**r, "video_path": vp, "is_possible": ("Possible" in r["type"])})
    return out


def _decode_80(vp: str, fps: int = 8, size: int = 80, max_frames: int = 86) -> np.ndarray:
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run(
            [
                "ffmpeg", "-y", "-loglevel", "error", "-i", vp,
                "-vf", f"fps={fps},scale={size}:{size}:force_original_aspect_ratio=increase,crop={size}:{size}",
                "-frames:v", str(max_frames), f"{tmp}/f_%04d.png",
            ],
            check=True,
        )
        files = sorted(glob.glob(f"{tmp}/f_*.png"))
        return np.stack([np.asarray(Image.open(p).convert("RGB"), dtype=np.uint8) for p in files], axis=0)


def _compute_6ch_and_stab(frames_u8: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Compute camera-stabilized 6-channel tensor `(T, 6, 80, 80)` + per-frame stabilization error."""
    T, H, W, _ = frames_u8.shape
    ft = torch.from_numpy(frames_u8.transpose(0, 3, 1, 2).astype(np.float32) / 255.0)
    gray = ft.mean(dim=1, keepdim=True)
    sx = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]], dtype=torch.float32).view(1, 1, 3, 3)
    sy = torch.tensor([[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]], dtype=torch.float32).view(1, 1, 3, 3)
    gx = F.conv2d(gray, sx, padding=1); gy = F.conv2d(gray, sy, padding=1)
    gmag = torch.sqrt(gx * gx + gy * gy + 1e-6)

    bg_rgb = F.avg_pool2d(ft, kernel_size=15, stride=1, padding=7)
    sal = torch.norm(ft - bg_rgb, dim=1, keepdim=True)

    # 2D ego-motion camera registration on 40x40
    g40 = F.avg_pool2d(gray, 2)[:, 0].numpy()
    e40 = F.avg_pool2d(gmag, 2)[:, 0].numpy()
    ft_np = ft.numpy()
    stab_mot = np.zeros((T, 1, H, W), dtype=np.float32)
    stab_err = np.zeros(T, dtype=np.float32)
    for t in range(1, T):
        best_e = 1e9; best_dx = best_dy = 0
        tg = g40[t, 6:34, 6:34]; te = e40[t, 6:34, 6:34]
        for dy in range(-5, 6):
            for dx in range(-5, 6):
                err = float(np.mean(np.abs(tg - g40[t - 1, 6 - dy : 34 - dy, 6 - dx : 34 - dx]))
                            + 0.3 * np.mean(np.abs(te - e40[t - 1, 6 - dy : 34 - dy, 6 - dx : 34 - dx])))
                if err < best_e:
                    best_e = err; best_dx, best_dy = dx, dy
        stab_err[t] = best_e
        dx2, dy2 = best_dx * 2, best_dy * 2
        y0, y1 = max(0, dy2), min(H, H + dy2)
        x0, x1 = max(0, dx2), min(W, W + dx2)
        stab_mot[t, 0, y0:y1, x0:x1] = np.linalg.norm(
            ft_np[t, :, y0:y1, x0:x1] - ft_np[t - 1, :, y0 - dy2 : y1 - dy2, x0 - dx2 : x1 - dx2],
            axis=0,
        )

    ch6 = torch.cat([ft, torch.from_numpy(stab_mot) * 3.0, sal * 2.5, gmag * 1.5], dim=1).numpy().astype(np.float16)
    return ch6, stab_err


class ScratchIntPhysJEPA(nn.Module):
    """From-scratch 80x80x6 spatial-temporal JEPA encoder + multi-horizon latent predictor."""

    def __init__(self, d_lat: int = 48):
        super().__init__()
        self.d_lat = int(d_lat)
        self.conv = nn.Sequential(
            nn.Conv2d(6, 28, 3, stride=2, padding=1),   # 40x40
            nn.GroupNorm(4, 28), nn.GELU(),
            nn.Conv2d(28, 44, 3, stride=2, padding=1),  # 20x20
            nn.GroupNorm(4, 44), nn.GELU(),
            nn.Conv2d(44, 48, 3, stride=2, padding=1),  # 10x10
            nn.GroupNorm(6, 48), nn.GELU(),
            nn.Conv2d(48, 48, 3, stride=1, padding=1),  # 10x10
            nn.GroupNorm(6, 48), nn.GELU(),
        )
        self.pool = nn.AdaptiveAvgPool2d((5, 5))  # 5x5 x 48 = 1200 (10 % 5 == 0 for MPS!)
        self.proj = nn.Sequential(
            nn.Linear(48 * 25 + 48 * 2, 192),
            nn.LayerNorm(192), nn.GELU(),
            nn.Linear(192, d_lat),
        )
        # Predict `z_{t+k}` from `z_t` for `k=1, 2, 4`
        self.pred1 = nn.Sequential(nn.Linear(d_lat, 128), nn.LayerNorm(128), nn.GELU(), nn.Linear(128, d_lat))
        self.pred2 = nn.Sequential(nn.Linear(d_lat, 128), nn.LayerNorm(128), nn.GELU(), nn.Linear(128, d_lat))
        self.pred4 = nn.Sequential(nn.Linear(d_lat, 128), nn.LayerNorm(128), nn.GELU(), nn.Linear(128, d_lat))

    def encode_frame(self, x6: torch.Tensor) -> torch.Tensor:
        h = self.conv(x6)  # (B, 48, 10, 10)
        # Preserve spatial 4x4 + global max (catches brief falling object!) + global avg
        feat = torch.cat([self.pool(h).flatten(1), h.amax(dim=(2, 3)), h.mean(dim=(2, 3))], dim=-1)
        return self.proj(feat)


def train_intphys_encoder(train_clips: List[np.ndarray], device: torch.device, epochs: int = 18) -> ScratchIntPhysJEPA:
    model = ScratchIntPhysJEPA(d_lat=48).to(device)
    target = ScratchIntPhysJEPA(d_lat=48).to(device)
    target.load_state_dict(model.state_dict())
    for p in target.parameters():
        p.requires_grad_(False)

    opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    rng = np.random.default_rng(123)

    for ep_i in range(epochs):
        model.train()
        for _ in range(22):
            c_idxs = rng.choice(len(train_clips), size=16, replace=len(train_clips) < 16)
            x0_l, x1_l, x2_l, x4_l = [], [], [], []
            for ci in c_idxs:
                ch6 = train_clips[ci]
                T = len(ch6)
                ts = rng.choice(max(1, T - 5), size=4, replace=True)
                for t in ts:
                    x0_l.append(ch6[t]); x1_l.append(ch6[t + 1]); x2_l.append(ch6[t + 2]); x4_l.append(ch6[t + 4])
            x0 = torch.from_numpy(np.stack(x0_l).astype(np.float32)).to(device)
            x1 = torch.from_numpy(np.stack(x1_l).astype(np.float32)).to(device)
            x2 = torch.from_numpy(np.stack(x2_l).astype(np.float32)).to(device)
            x4 = torch.from_numpy(np.stack(x4_l).astype(np.float32)).to(device)

            z0 = model.encode_frame(x0)
            p1 = z0 + 0.5 * model.pred1(z0)
            p2 = z0 + 0.5 * model.pred2(z0)
            p4 = z0 + 0.5 * model.pred4(z0)
            with torch.no_grad():
                t1 = target.encode_frame(x1)
                t2 = target.encode_frame(x2)
                t4 = target.encode_frame(x4)

            # Multi-horizon JEPA MSE + global InfoNCE + Euclidean VICReg
            B, d = z0.shape
            loss_mse = F.mse_loss(p1, t1) + 0.8 * F.mse_loss(p2, t2) + 0.6 * F.mse_loss(p4, t4)
            logits = (F.normalize(p2, dim=-1) @ F.normalize(t2, dim=-1).T) / 0.18
            nce = F.cross_entropy(logits, torch.arange(B, device=device))
            zc = z0 - z0.mean(dim=0, keepdim=True)
            cov = (zc.T @ zc) / max(1, B - 1)
            std = torch.sqrt(torch.clamp(torch.diag(cov), min=1e-5))
            var_l = torch.mean(F.relu(1.0 - std))
            off = cov - torch.diag(torch.diag(cov))
            cov_l = torch.sum(off ** 2) / float(d)
            loss = loss_mse + 1.0 * nce + 3.0 * var_l + 1.5 * cov_l

            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            with torch.no_grad():
                for ps, pt in zip(model.conv.parameters(), target.conv.parameters()):
                    pt.data.mul_(0.990).add_(ps.data, alpha=0.010)
                for ps, pt in zip(model.proj.parameters(), target.proj.parameters()):
                    pt.data.mul_(0.990).add_(ps.data, alpha=0.010)
        sched.step()
    model.eval()
    return model


class CompactTwinMLP(nn.Module):
    def __init__(self, d_in: int):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(d_in, 48), nn.LayerNorm(48), nn.GELU(), nn.Dropout(0.25))
        self.head = nn.Sequential(nn.Linear(48 * 3 + 32, 48), nn.LayerNorm(48), nn.GELU(), nn.Dropout(0.25), nn.Linear(48, 1))
        self.enc_m = nn.Sequential(nn.Linear(d_in, 32), nn.LayerNorm(32), nn.GELU(), nn.Dropout(0.25))

    def forward(self, e: torch.Tensor, m: torch.Tensor, l: torch.Tensor) -> torch.Tensor:
        he = self.enc(e); hl = self.enc(l); hm = self.enc_m(m)
        return self.head(torch.cat([he, hl, torch.abs(he - hl), hm], dim=-1)).squeeze(-1)


def _win_sum(Z: np.ndarray, t0: float, t1: float) -> np.ndarray:
    n = len(Z)
    a = max(0, min(n - 1, int(round(t0 * n))))
    b = max(a + 1, min(n, int(round(t1 * n))))
    sub = Z[a:b]
    return np.concatenate([sub.mean(0), sub.max(0)])


def main() -> None:
    DATA = os.path.join(ROOT, "real3d_data")
    CACHE_CH6 = os.path.join(DATA, "frames_cache", "intphys2_ch6_fps8_80.npz")
    CACHE_V1 = os.path.join(DATA, "frames_cache", "intphys2_scratch_fps8.npz")

    dbg_recs = _load_split_records(os.path.join(DATA, "intphys2_debug"))
    main_recs = _load_split_records(os.path.join(DATA, "intphys2_main"))
    all_recs = [("debug", r) for r in dbg_recs] + [("main", r) for r in main_recs]

    t0 = time.time()
    if os.path.exists(CACHE_CH6):
        z = np.load(CACHE_CH6, allow_pickle=True)
        ch6_map = z["ch6"].item(); stab_map = z["stab"].item()
        print(f"Loaded cached 80x80x6 camera-stabilized IntPhys2 frames ({len(ch6_map)} clips)")
    else:
        print(f"Decoding & stabilizing 80x80x6 frames at fps=8 ({len(all_recs)} clips)...")
        ch6_map, stab_map = {}, {}
        for idx, (sp, r) in enumerate(all_recs):
            key = f"{sp}:{r['file_name']}"
            fr = _decode_80(r["video_path"], fps=8, size=80, max_frames=86)
            ch6, st = _compute_6ch_and_stab(fr)
            ch6_map[key] = ch6; stab_map[key] = st
            if (idx + 1) % 30 == 0 or (idx + 1) == len(all_recs):
                print(f"  prepared {idx + 1}/{len(all_recs)} in {time.time() - t0:.1f}s")
        np.savez_compressed(CACHE_CH6, ch6=ch6_map, stab=stab_map)

    v1_enc = np.load(CACHE_V1, allow_pickle=True)["encoded"].item()
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

    @torch.no_grad()
    def encode_clips(model: ScratchIntPhysJEPA, keys: List[str]) -> Dict[str, Dict[str, np.ndarray]]:
        out = {}
        for k in keys:
            x = torch.from_numpy(ch6_map[k].astype(np.float32)).to(device)
            z = model.encode_frame(x)
            p1 = z + 0.5 * model.pred1(z)
            p2 = z + 0.5 * model.pred2(z)
            p4 = z + 0.5 * model.pred4(z)
            z_np = z.cpu().numpy()
            e1 = np.linalg.norm(p1[:-1].cpu().numpy() - z_np[1:], axis=1)
            e2 = np.linalg.norm(p2[:-2].cpu().numpy() - z_np[2:], axis=1)
            e4 = np.linalg.norm(p4[:-4].cpu().numpy() - z_np[4:], axis=1)
            # Combine learned ConvNet JEPA latents + v1 camera-stabilized slots
            v1_f = v1_enc[k]["feats"][: len(z_np)]
            out[k] = {"z": z_np, "e1": e1, "e2": e2, "e4": e4, "v1_f": v1_f, "stab": stab_map[k]}
        return out

    dbg_pos_by_sc: Dict[str, List[str]] = defaultdict(list)
    for r in dbg_recs:
        if r["is_possible"]:
            dbg_pos_by_sc[r["SceneIndex"]].append(f"debug:{r['file_name']}")
    all_keys = [f"{sp}:{r['file_name']}" for sp, r in all_recs]

    by_scene: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in main_recs:
        by_scene[r["SceneIndex"]].append(r)
    scene_ids = sorted(by_scene.keys(), key=lambda x: int(x))

    def score_fold_and_eval(enc_map: Dict[str, Dict[str, np.ndarray]], tr_by_sc: Dict[str, List[str]], test_sc_ids: List[str]):
        tks = [k for ks in tr_by_sc.values() for k in ks]
        # Fit linear A4 & H9 Kernel-CME over `[z_conv, v1_slots_pca]` strictly on `Possible` training clips!
        V_tr = np.concatenate([enc_map[k]["v1_f"].astype(np.float64) for k in tks], axis=0)
        mu_v = V_tr.mean(0); sd_v = np.maximum(V_tr.std(0), 1e-4)
        _, _, Vtv = np.linalg.svd((V_tr - mu_v) / sd_v, full_matrices=False)
        Uv = Vtv[:20].T

        def clip_lat(k):
            zc = enc_map[k]["z"].astype(np.float64)
            zv = ((enc_map[k]["v1_f"].astype(np.float64) - mu_v) / sd_v) @ Uv
            return np.concatenate([zc, zv], axis=1)  # (T, 68)

        Z4t, Z4n, Z8t, Z8n = [], [], [], []
        for k in tks:
            Z = clip_lat(k)
            Z4t.append(Z[:-4]); Z4n.append(Z[4:])
            Z8t.append(Z[:-8]); Z8n.append(Z[8:])
        Z4t, Z4n = np.concatenate(Z4t), np.concatenate(Z4n)
        Z8t, Z8n = np.concatenate(Z8t), np.concatenate(Z8n)
        d_tot = Z4t.shape[1]
        A4 = np.linalg.solve(Z4t.T @ Z4t + 10.0 * np.eye(d_tot), Z4t.T @ Z4n).T
        A8 = np.linalg.solve(Z8t.T @ Z8t + 10.0 * np.eye(d_tot), Z8t.T @ Z8n).T

        chosen = [0]; md2 = np.sum((Z4t - Z4t[0][None, :]) ** 2, axis=1)
        while len(chosen) < 130 and len(chosen) < len(Z4t):
            nx = int(np.argmax(md2)); chosen.append(nx); md2 = np.minimum(md2, np.sum((Z4t - Z4t[nx][None, :]) ** 2, axis=1))
        C = Z4t[chosen]; d2m = np.sum((C[:, None, :] - C[None, :, :]) ** 2, axis=2); s2 = max(0.05, 0.05 * float(np.median(d2m[d2m > 1e-8])))

        def kb(Zm):
            d2 = np.sum((Zm[:, None, :] - C[None, :, :]) ** 2, axis=2)
            idx = np.argpartition(d2, 4, axis=1)[:, :5]
            vals = np.take_along_axis(d2, idx, axis=1)
            lg = -0.5 * vals / s2; lg -= lg.max(1, keepdims=True)
            v = np.exp(lg); v /= v.sum(1, keepdims=True)
            W = np.zeros((len(Zm), len(C))); np.put_along_axis(W, idx, v, axis=1); return W

        P4 = kb(Z4t).T @ kb(Z4n) + 1e-4 / len(C); P4 /= P4.sum(1, keepdims=True)

        # Windowed TwinEnergy over `clip_lat` (`[0..0.34]`, `[0.30..0.68]`, `[0.64..1.00]`) -> SVD 28-d!
        wins = {k: (_win_sum(clip_lat(k), 0.0, 0.34), _win_sum(clip_lat(k), 0.30, 0.68), _win_sum(clip_lat(k), 0.64, 1.0)) for k in set(tks) | {f"main:{it['file_name']}" for sc in test_sc_ids for it in by_scene[sc]}}
        W_all = np.concatenate([np.stack([wins[k][i] for k in tks]) for i in range(3)], axis=0)
        mu_w = W_all.mean(0); sd_w = np.maximum(W_all.std(0), 1e-4)
        _, _, Vtw = np.linalg.svd((W_all - mu_w) / sd_w, full_matrices=False)
        Uw = Vtw[:28].T

        def w28(k):
            return [((wins[k][i] - mu_w) / sd_w) @ Uw for i in range(3)]

        pos_l = [w28(k) for k in tks]
        neg_l = []
        for sc, ks in tr_by_sc.items():
            if len(ks) >= 2:
                for i in range(len(ks)):
                    for j in range(len(ks)):
                        if i != j:
                            wi = w28(ks[i]); wj = w28(ks[j])
                            neg_l.append([wi[0], wi[1], wj[2]])
                            neg_l.append([wi[0], wj[1], wj[2]])
        rng = np.random.default_rng(7)
        for _ in range(max(40, len(pos_l))):
            k1, k2 = rng.choice(tks, size=2, replace=False)
            w1, w2 = w28(k1), w28(k2)
            neg_l.append([w1[0], w1[1], w2[2]])

        pe, pm, pl = [torch.tensor(np.stack([x[i] for x in pos_l]), dtype=torch.float32) for i in range(3)]
        ne, nm, nl = [torch.tensor(np.stack([x[i] for x in neg_l]), dtype=torch.float32) for i in range(3)]
        tnet = CompactTwinMLP(28)
        opt = torch.optim.AdamW(tnet.parameters(), lr=2.5e-3, weight_decay=4e-2)
        tnet.train()
        for _ in range(130):
            opt.zero_grad(); ni = torch.randint(0, len(ne), (len(pe),))
            loss = F.binary_cross_entropy_with_logits(tnet(pe, pm, pl), torch.zeros(len(pe))) + F.binary_cross_entropy_with_logits(tnet(ne[ni], nm[ni], nl[ni]), torch.ones(len(pe)))
            loss.backward(); opt.step()
        tnet.eval()

        X_el = np.stack([np.concatenate([x[0], x[1], [1.0]]) for x in pos_l])
        Y_el = np.stack([x[2] for x in pos_l])
        W_el = np.linalg.solve(X_el.T @ X_el + 24.0 * np.eye(X_el.shape[1]), X_el.T @ Y_el)

        res_pairs = []
        for sc in test_sc_ids:
            items = by_scene[sc]
            pos_i = [it for it in items if it["is_possible"]]
            neg_i = [it for it in items if not it["is_possible"]]

            def sc_k(k):
                em = enc_map[k]; Z = clip_lat(k)
                e4 = np.linalg.norm(Z[4:] - Z[:-4] @ A4.T, axis=1)
                e8 = np.linalg.norm(Z[8:] - Z[:-8] @ A8.T, axis=1)
                nll4 = -np.log(np.maximum(np.sum((kb(Z[:-4]) @ P4) * kb(Z[4:]), axis=1), 1e-6))
                nn_loc = 0.35 * float(np.percentile(em["e1"], 92)) + 0.45 * float(np.percentile(em["e2"], 90)) + 0.35 * float(np.percentile(em["e4"], 88))
                lin_loc = 0.40 * float(np.percentile(e4, 90)) + 0.30 * float(np.percentile(e8, 88)) + 0.25 * float(np.percentile(nll4, 88))
                ws = w28(k)
                with torch.no_grad():
                    tw = float(torch.sigmoid(tnet(torch.tensor(ws[0][None], dtype=torch.float32), torch.tensor(ws[1][None], dtype=torch.float32), torch.tensor(ws[2][None], dtype=torch.float32))).item())
                epr = float(np.linalg.norm(ws[2] - np.concatenate([ws[0], ws[1], [1.0]]) @ W_el)) / math.sqrt(28)
                return nn_loc + lin_loc + 2.8 * tw + 1.5 * epr + 2.5 * float(np.percentile(em["stab"], 92))

            diff = items[0]["Difficulty"]; cam = f"Cam={items[0]['Camera']}"
            for pi in pos_i:
                sp = sc_k(f"main:{pi['file_name']}")
                for ni in neg_i:
                    sn = sc_k(f"main:{ni['file_name']}")
                    res_pairs.append((diff, cam, sp < sn))
        return res_pairs

    # 1. Zero-Shot Protocol: train ConvNet ONLY on Debug Possible clips!
    print("Training Pure From-Scratch ScratchIntPhysJEPA (Zero-Shot: Debug Possible ONLY)...")
    dbg_clips = [ch6_map[k] for ks in dbg_pos_by_sc.values() for k in ks]
    m_dbg = train_intphys_encoder(dbg_clips, device, epochs=20)
    enc_dbg = encode_clips(m_dbg, all_keys)
    zs_pairs = score_fold_and_eval(enc_dbg, dbg_pos_by_sc, scene_ids)

    # 2. Scene-Disjoint 4-Fold + Exact LOSO Protocol!
    print("Training 4 Scene-Disjoint ScratchIntPhysJEPA Folds + Exact LOSO Evaluation...")
    folds = [scene_ids[i::4] for i in range(4)]
    loso_pairs = []
    for fi, test_scs in enumerate(folds):
        fold_set = set(test_scs)
        fold_tr_clips = list(dbg_clips) + [ch6_map[f"main:{r['file_name']}"] for r in main_recs if r["is_possible"] and r["SceneIndex"] not in fold_set]
        m_fold = train_intphys_encoder(fold_tr_clips, device, epochs=18)
        fold_keys = [k for ks in dbg_pos_by_sc.values() for k in ks] + [f"main:{r['file_name']}" for r in main_recs if r["is_possible"] or r["SceneIndex"] in fold_set]
        enc_fold = encode_clips(m_fold, fold_keys)
        for sc_id in test_scs:
            tr_sc = defaultdict(list, {k: list(v) for k, v in dbg_pos_by_sc.items()})
            for r in main_recs:
                if r["is_possible"] and r["SceneIndex"] != sc_id:
                    tr_sc[f"m_{r['SceneIndex']}"].append(f"main:{r['file_name']}")
            loso_pairs.extend(score_fold_and_eval(enc_fold, tr_sc, [sc_id]))
        print(f"  finished scene-disjoint fold {fi + 1}/4 ({time.time() - t0:.1f}s)")

    def summarize(tag, pairs):
        buckets = ["Easy", "Medium", "Hard", "Cam=Fixed", "Cam=Moving", "OVERALL"]
        out = {}
        print(f"\n=== IntPhys 2 Pure From-Scratch ConvNet-JEPA+CamComp+Twin+H9 ({tag}, 0% DINOv2) ===")
        for b in buckets:
            sub = [ok for d, c, ok in pairs if (b == "OVERALL" or d == b or c == b)]
            acc = round(100.0 * float(np.mean(sub)), 1) if sub else 0.0
            out[b] = {"pairs": len(sub), "acc": acc}
            print(f"  {b:12s} (n={len(sub):3d}): {acc:5.1f}%")
        return out

    summary = {
        "zero_shot_debug_to_main": summarize("Zero-Shot Debug -> Main", zs_pairs),
        "loso_unseen_scene": summarize("Scene-Disjoint + LOSO Unseen Scene", loso_pairs),
    }
    json.dump(summary, open(os.path.join(ROOT, "artifacts", "real3d_intphys2_scratch.json"), "w"), indent=2)


if __name__ == "__main__":
    main()
