"""High-Res 3D Vision Backbone (DINOv2-small 224x224) + Partial 3D Occlusion Belief Filter."""

from __future__ import annotations

import glob
import subprocess
import tempfile
from typing import List, Optional, Tuple

import numpy as np
import torch
from PIL import Image
from transformers import AutoModel

_IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 3, 1, 1)
_IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 3, 1, 1)


def load_video_frames_ffmpeg(video_path: str, max_frames: int = 48, fps: int = 8, size: int = 224) -> np.ndarray:
    """Decode any `.mp4`/`.webm` video into `(T, size, size, 3)` uint8 RGB via `ffmpeg`."""
    with tempfile.TemporaryDirectory() as tmp:
        pat = f"{tmp}/f_%04d.png"
        cmd = [
            "ffmpeg", "-y", "-loglevel", "error", "-i", video_path,
            "-vf", f"fps={fps},scale={size}:{size}:force_original_aspect_ratio=increase,crop={size}:{size}",
            "-frames:v", str(max_frames), pat,
        ]
        subprocess.run(cmd, check=True)
        files = sorted(glob.glob(f"{tmp}/f_*.png"))
        if not files:
            raise RuntimeError(f"No frames decoded from {video_path}")
        frames = [np.asarray(Image.open(p).convert("RGB"), dtype=np.uint8) for p in files]
        return np.stack(frames, axis=0)


class HighResDINOv2Backbone:
    """Frozen `facebook/dinov2-small` 224x224 visual + spatial-motion feature extractor."""

    def __init__(self, device: Optional[str] = None, use_fp16_on_cuda: bool = True):
        if device is None:
            if torch.cuda.is_available():
                device = "cuda"
            elif torch.backends.mps.is_available():
                device = "mps"
            else:
                device = "cpu"
        self.device = torch.device(device)
        self.use_fp16_on_cuda = bool(use_fp16_on_cuda)
        self.model = AutoModel.from_pretrained("facebook/dinov2-small").to(self.device)
        self.model.eval()
        self.dim = 768

    @torch.no_grad()
    def encode_video_frames(self, frames_rgb: np.ndarray, batch_size: int = 32) -> Tuple[np.ndarray, np.ndarray]:
        T = len(frames_rgb)
        if frames_rgb.shape[1] != 224 or frames_rgb.shape[2] != 224:
            resized = [np.asarray(Image.fromarray(f).resize((224, 224), Image.Resampling.BILINEAR), dtype=np.uint8) for f in frames_rgb]
            arr = np.stack(resized, axis=0)
        else:
            arr = frames_rgb

        x = arr.transpose(0, 3, 1, 2).astype(np.float32) / 255.0
        x = (x - _IMAGENET_MEAN) / _IMAGENET_STD

        cls_list, patch_list = [], []
        use_amp = self.use_fp16_on_cuda and (self.device.type == "cuda")
        for s in range(0, T, batch_size):
            xb = torch.from_numpy(x[s : s + batch_size]).to(self.device, non_blocking=(self.device.type == "cuda"))
            if use_amp:
                with torch.autocast(device_type="cuda", dtype=torch.float16):
                    out = self.model(pixel_values=xb).last_hidden_state
            else:
                out = self.model(pixel_values=xb).last_hidden_state
            cls_list.append(out[:, 0].float().cpu().numpy())
            patch_list.append(out[:, 1:].float().cpu().numpy())
        return np.concatenate(cls_list, axis=0).astype(np.float32), np.concatenate(patch_list, axis=0).astype(np.float32)

    @staticmethod
    def compute_motion_salience_features(cls_seq: np.ndarray, patch_seq: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        T = len(cls_seq)
        feats = np.zeros((T, 768), dtype=np.float64)
        motion_energy = np.zeros(T, dtype=np.float64)
        for t in range(T):
            c = cls_seq[t].astype(np.float64)
            c /= max(float(np.linalg.norm(c)), 1e-6)
            if t == 0:
                p_sal = patch_seq[t].mean(axis=0).astype(np.float64)
                motion_energy[t] = 0.0
            else:
                dp = np.linalg.norm(patch_seq[t] - patch_seq[t - 1], axis=1)
                motion_energy[t] = float(np.mean(np.sort(dp)[-24:]))
                w = np.exp(np.clip(dp * 0.35, 0.0, 6.0))
                w /= max(float(w.sum()), 1e-6)
                p_sal = (w[:, None] * patch_seq[t]).sum(axis=0).astype(np.float64)
            p_sal /= max(float(np.linalg.norm(p_sal)), 1e-6)
            v = np.concatenate([c, p_sal])
            v /= max(float(np.linalg.norm(v)), 1e-6)
            feats[t] = v
        return feats, motion_energy


def spatial_invariant_patch_feat(p16_curr: np.ndarray, p16_prev: np.ndarray) -> np.ndarray:
    """Extract domain- & color-invariant 642-d spatial+motion+centroid feature from DINOv2 16x16 patches."""
    pc = p16_curr.reshape(16, 16, 384).astype(np.float64)
    pp = p16_prev.reshape(16, 16, 384).astype(np.float64)
    pc_n = pc / np.maximum(np.linalg.norm(pc, axis=-1, keepdims=True), 1e-6)
    pp_n = pp / np.maximum(np.linalg.norm(pp, axis=-1, keepdims=True), 1e-6)

    bg_c = np.median(pc_n[4:15, :, :], axis=(0, 1), keepdims=True)
    bg_p = np.median(pp_n[4:15, :, :], axis=(0, 1), keepdims=True)
    fg_c = pc_n - bg_c
    fg_p = pp_n - bg_p

    sal_map = np.linalg.norm(fg_c, axis=-1)
    mot_map = np.linalg.norm(pc_n - pp_n, axis=-1)

    sal_c = sal_map.reshape(8, 2, 8, 2).mean(axis=(1, 3)).ravel()
    mot_d = mot_map.reshape(8, 2, 8, 2).mean(axis=(1, 3)).ravel()

    ys_g, xs_g = np.meshgrid(np.linspace(0.0, 1.0, 16), np.linspace(0.0, 1.0, 16), indexing="ij")
    mw = np.exp(np.clip((mot_map[4:15, :] + 0.35 * sal_map[4:15, :]) * 3.0, 0.0, 8.0))
    mw /= max(float(mw.sum()), 1e-8)
    cx_m = float(np.sum(mw * xs_g[4:15, :]))
    cy_m = float(np.sum(mw * ys_g[4:15, :]))

    g4_c = fg_c.reshape(4, 4, 4, 4, 384).mean(axis=(1, 3))
    g4_p = fg_p.reshape(4, 4, 4, 4, 384).mean(axis=(1, 3))
    dir_c = g4_c[:, :, :16].ravel()
    dir_d = (g4_c - g4_p)[:, :, :16].ravel()
    return np.concatenate([sal_c, mot_d, dir_c, dir_d, [cx_m, cy_m]])


def extract_invariant_sequence(patch_seq: np.ndarray) -> np.ndarray:
    T = len(patch_seq)
    return np.stack([spatial_invariant_patch_feat(patch_seq[t], patch_seq[max(0, t - 1)]) for t in range(T)], axis=0)


class OcclusionBeliefFilter:
    """Object-Permanent Latent Filter: tracks physical trajectory through partial 3D occlusion."""

    def __init__(self, d_sub: int = 32, process_noise: float = 0.08, obs_noise: float = 0.04):
        self.d_sub = int(d_sub)
        self.q_noise = float(process_noise)
        self.r_noise = float(obs_noise)

    @staticmethod
    def estimate_visibility(patch_t: np.ndarray, patch_prev: Optional[np.ndarray], motion_hist: List[float]) -> float:
        if patch_prev is None or len(motion_hist) < 3:
            return 1.0
        dp = np.linalg.norm(patch_t - patch_prev, axis=1)
        cur_m = float(np.mean(np.sort(dp)[-24:]))
        ref_m = max(0.5, float(np.percentile(motion_hist[-12:], 75)))
        ratio = cur_m / max(ref_m, 1e-4)
        if ratio < 0.32:
            return max(0.08, ratio * 1.5)
        return 1.0

    def filter_trajectory(
        self,
        Z_sub: np.ndarray,
        A_dyn: np.ndarray,
        b_dyn: np.ndarray,
        visibilities: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        T, _ = Z_sub.shape
        Z_bel = np.zeros_like(Z_sub)
        uncert = np.zeros(T, dtype=np.float64)
        surprises = np.zeros(T, dtype=np.float64)

        z = Z_sub[0].copy()
        P_var = 0.05
        Z_bel[0] = z
        uncert[0] = P_var

        for t in range(1, T):
            z_pred = A_dyn @ z + b_dyn
            P_pred = P_var + self.q_noise
            vis = float(np.clip(visibilities[t], 0.06, 1.0))

            err = Z_sub[t] - z_pred
            surprises[t] = vis * float(np.linalg.norm(err))

            R_eff = self.r_noise / (vis * vis)
            K = P_pred / (P_pred + R_eff)
            z = z_pred + K * err
            P_var = (1.0 - K) * P_pred
            Z_bel[t] = z
            uncert[t] = P_var

        return Z_bel, uncert, surprises
