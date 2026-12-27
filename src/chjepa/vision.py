"""Pure From-Scratch Multi-Scale Spatial-Motion Vision Encoder + Occlusion Belief Filter.

Zero pretrained weights (no DINOv2, no ImageNet, no HuggingFace `transformers`).
Extracts illumination- & color-invariant spatial salience, frame-to-frame motion,
Sobel edge maps, and motion centroids directly from RGB frames or `.mp4`/`.webm` video.
"""

from __future__ import annotations

import glob
import subprocess
import tempfile
from typing import List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image


def load_video_frames_ffmpeg(video_path: str, max_frames: int = 48, fps: int = 8, size: int = 128) -> np.ndarray:
    """Decode any `.mp4`/`.webm`/`.mov` video into `(T, size, size, 3)` uint8 RGB via `ffmpeg`."""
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


class ScratchVideoMotionEncoder:
    """Pure from-scratch multi-scale spatial-motion, Sobel edge, and foreground salience encoder."""

    def __init__(self, size: int = 128):
        self.size = int(size)
        self.dim = 226
        self.sx = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]], dtype=torch.float32).view(1, 1, 3, 3)
        self.sy = torch.tensor([[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]], dtype=torch.float32).view(1, 1, 3, 3)

    def encode_sequence(self, frames_rgb: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Encode `(T, H, W, 3)` RGB frames -> `(T, 224)` normalized features & `(T,)` motion energy."""
        arr = np.stack(
            [
                np.asarray(Image.fromarray(f).resize((self.size, self.size), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0
                if (f.shape[0] != self.size or f.shape[1] != self.size)
                else f.astype(np.float32) / 255.0
                for f in frames_rgb
            ],
            axis=0,
        )
        T = len(arr)
        ft = torch.from_numpy(arr.transpose(0, 3, 1, 2))
        if self.size != 128:
            ft = F.interpolate(ft, size=(128, 128), mode="bilinear", align_corners=False)
        gray = ft.mean(dim=1, keepdim=True)
        gx = F.conv2d(gray, self.sx, padding=1)
        gy = F.conv2d(gray, self.sy, padding=1)
        gmag = torch.sqrt(gx * gx + gy * gy + 1e-6)

        bg_local = F.avg_pool2d(ft, kernel_size=17, stride=1, padding=8)
        sal = torch.norm(ft - bg_local, dim=1, keepdim=True)

        mot = torch.zeros_like(gray)
        mot[1:] = torch.norm(ft[1:] - ft[:-1], dim=1, keepdim=True)
        signed_d = torch.zeros_like(gray)
        signed_d[1:] = gray[1:] - gray[:-1]

        s120 = sal[:, :, 4:124, 4:124]
        m120 = mot[:, :, 4:124, 4:124]
        g120 = gmag[:, :, 4:124, 4:124]
        sd120 = signed_d[:, :, 4:124, 4:124]

        sal_6 = F.avg_pool2d(s120, 20).reshape(T, 36)
        mot_6 = F.avg_pool2d(m120, 20).reshape(T, 36)
        edg_6 = F.avg_pool2d(g120, 20).reshape(T, 36)
        sd_6 = F.avg_pool2d(sd120, 20).reshape(T, 36)
        rgb_4 = F.avg_pool2d(ft, 32).reshape(T, 48)
        edg_4o = torch.cat(
            [
                F.avg_pool2d(gy.abs(), 32).reshape(T, 16),
                F.avg_pool2d(gx.abs(), 32).reshape(T, 16),
            ],
            dim=1,
        )

        ys = torch.linspace(-1.0, 1.0, 120).view(1, 120, 1).expand(1, 120, 120).reshape(1, 14400)
        xs = torch.linspace(-1.0, 1.0, 120).view(1, 1, 120).expand(1, 120, 120).reshape(1, 14400)
        mw = F.softmax(m120.reshape(T, 14400) * 18.0 + s120.reshape(T, 14400) * 4.0, dim=-1)
        cx = torch.sum(mw * xs, dim=-1, keepdim=True)
        cy = torch.sum(mw * ys, dim=-1, keepdim=True)
        mot_e = m120.amax(dim=(2, 3)).squeeze(-1).numpy().astype(np.float64)
        mot_p95 = np.percentile(m120.numpy()[:, 0], 96, axis=(1, 2)).astype(np.float64)

        feats = torch.cat(
            [mot_6 * 6.0, sal_6 * 3.5, edg_6 * 2.5, sd_6 * 6.0, rgb_4 * 1.5, edg_4o * 2.0, cx * 2.0, cy * 2.0],
            dim=1,
        ).numpy().astype(np.float64)
        norms = np.maximum(np.linalg.norm(feats, axis=1, keepdims=True), 1e-6)
        feats = feats / norms
        return feats.astype(np.float32), np.maximum(mot_e * 0.4, mot_p95).astype(np.float32)

    def encode_video_frames(self, frames_rgb: np.ndarray, batch_size: int = 32) -> Tuple[np.ndarray, np.ndarray]:
        """Compatibility helper returning `(feats, feats)` purely from-scratch."""
        feats, _ = self.encode_sequence(frames_rgb)
        return feats, feats


def spatial_invariant_patch_feat(frame_curr: np.ndarray, frame_prev: Optional[np.ndarray] = None) -> np.ndarray:
    """Extract pure from-scratch 224-d spatial+motion feature from `(H, W, 3)` RGB frames or 224-d features."""
    if frame_curr.ndim == 1:
        return frame_curr.astype(np.float64)
    enc = ScratchVideoMotionEncoder(size=128)
    seq = np.stack([frame_prev if frame_prev is not None else frame_curr, frame_curr], axis=0)
    feats, _ = enc.encode_sequence(seq)
    return feats[1].astype(np.float64)


def extract_invariant_sequence(frames_rgb: np.ndarray) -> np.ndarray:
    """Extract `(T, 224)` pure from-scratch spatial-motion features from `(T, H, W, 3)` RGB frames."""
    if frames_rgb.ndim == 2:
        return frames_rgb.astype(np.float64)
    feats, _ = ScratchVideoMotionEncoder(size=128).encode_sequence(frames_rgb)
    return feats.astype(np.float64)


class OcclusionBeliefFilter:
    """Object-Permanent Latent Filter: tracks physical trajectory through partial 3D occlusion & dropout."""

    def __init__(self, d_sub: int = 32, process_noise: float = 0.08, obs_noise: float = 0.04):
        self.d_sub = int(d_sub)
        self.q_noise = float(process_noise)
        self.r_noise = float(obs_noise)

    @staticmethod
    def estimate_visibility(
        cur_energy: float,
        motion_hist: List[float],
    ) -> float:
        if len(motion_hist) < 3:
            return 1.0
        ref_m = max(0.015, float(np.percentile(motion_hist[-12:], 75)))
        ratio = float(cur_energy) / max(ref_m, 1e-4)
        if ratio < 0.30:
            return max(0.06, ratio * 1.4)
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
