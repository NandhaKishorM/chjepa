"""High-Res 3D Vision Backbone (DINOv2-small 224x224) + Partial 3D Occlusion Latent Belief Filter.

Combines:
  1. Frozen `facebook/dinov2-small` (22M params, 224x224 -> 256 spatial patch tokens x 384-d + CLS)
     producing rich 3D visual & spatial-motion features without torchvision or scratch CNN collapse.
  2. Latent Temporal Motion & Salience Pooling: captures 3D motion velocity across consecutive
     high-res frames strictly from spatial patch differences.
  3. `OcclusionBeliefFilter`: Kalman/Exponential Latent Belief Filter with automatic visual
     visibility gating. When a foreground 3D occluder hides the moving object/gripper across k frames,
     Kalman gain drops smoothly and `H9/H10` learned dynamics propagate the object's latent trajectory
     behind the occluder (object permanence) while inflating epistemic uncertainty for `CVaR_0.22`.
"""

from __future__ import annotations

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
    """Decode any real-world `.mp4`/`.webm` video into `(T, size, size, 3)` uint8 RGB via `ffmpeg`."""
    with tempfile.TemporaryDirectory() as tmp:
        pat = f"{tmp}/f_%04d.png"
        cmd = [
            "ffmpeg", "-y", "-loglevel", "error", "-i", video_path,
            "-vf", f"fps={fps},scale={size}:{size}:force_original_aspect_ratio=increase,crop={size}:{size}",
            "-frames:v", str(max_frames), pat,
        ]
        subprocess.run(cmd, check=True)
        import glob
        files = sorted(glob.glob(f"{tmp}/f_*.png"))
        if not files:
            raise RuntimeError(f"No frames decoded from {video_path}")
        frames = [np.asarray(Image.open(p).convert("RGB"), dtype=np.uint8) for p in files]
        return np.stack(frames, axis=0)


class HighResDINOv2Backbone:
    """Frozen `facebook/dinov2-small` 224x224 visual + spatial-motion feature extractor."""

    def __init__(self, device: Optional[str] = None):
        if device is None:
            device = "mps" if torch.backends.mps.is_available() else "cpu"
        self.device = torch.device(device)
        self.model = AutoModel.from_pretrained("facebook/dinov2-small").to(self.device)
        self.model.eval()
        self.dim = 384 * 2  # [global_CLS + spatial_motion_weighted_patch] = 768-d!

    @torch.no_grad()
    def encode_video_frames(self, frames_rgb: np.ndarray, batch_size: int = 32) -> Tuple[np.ndarray, np.ndarray]:
        """Encode `(T, H, W, 3)` uint8 RGB frames into `(T, 384)` CLS and `(T, 256, 384)` patch tokens."""
        T = len(frames_rgb)
        if frames_rgb.shape[1] != 224 or frames_rgb.shape[2] != 224:
            resized = [np.asarray(Image.fromarray(f).resize((224, 224), Image.Resampling.BILINEAR), dtype=np.uint8) for f in frames_rgb]
            arr = np.stack(resized, axis=0)
        else:
            arr = frames_rgb

        x = arr.transpose(0, 3, 1, 2).astype(np.float32) / 255.0
        x = (x - _IMAGENET_MEAN) / _IMAGENET_STD

        cls_list, patch_list = [], []
        for s in range(0, T, batch_size):
            xb = torch.from_numpy(x[s : s + batch_size]).to(self.device)
            out = self.model(pixel_values=xb).last_hidden_state  # (B, 257, 384)
            cls_list.append(out[:, 0].cpu().numpy())
            patch_list.append(out[:, 1:].cpu().numpy())
        return np.concatenate(cls_list, axis=0).astype(np.float32), np.concatenate(patch_list, axis=0).astype(np.float32)

    @staticmethod
    def compute_motion_salience_features(cls_seq: np.ndarray, patch_seq: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Fuse CLS + motion-salient spatial patch delta -> `(T, 768)` + per-frame motion energy `(T,)`."""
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
                dp = np.linalg.norm(patch_seq[t] - patch_seq[t - 1], axis=1)  # (256,)
                motion_energy[t] = float(np.mean(np.sort(dp)[-24:]))
                w = np.exp(np.clip(dp * 0.35, 0.0, 6.0))
                w /= max(float(w.sum()), 1e-6)
                p_sal = (w[:, None] * patch_seq[t]).sum(axis=0).astype(np.float64)
            p_sal /= max(float(np.linalg.norm(p_sal)), 1e-6)
            v = np.concatenate([c, p_sal])
            v /= max(float(np.linalg.norm(v)), 1e-6)
            feats[t] = v
        return feats, motion_energy


class OcclusionBeliefFilter:
    """Object-Permanent Latent Filter: tracks physical trajectory through partial 3D occlusion.

    When foreground 3D occluders hide the moving object (`motion_energy` drops suddenly or active
    object patches disappear behind an occluder), observation gain `K_t` lowers so latent state
    `z_belief` propagates along learned physical dynamics `(A_a, b_a)` and signals high surprise
    if the object fails to re-emerge (`IntPhys 2` Permanence violation) or emerges unexpectedly.
    """

    def __init__(self, d_sub: int = 32, process_noise: float = 0.08, obs_noise: float = 0.04):
        self.d_sub = int(d_sub)
        self.q_noise = float(process_noise)
        self.r_noise = float(obs_noise)

    @staticmethod
    def estimate_visibility(patch_t: np.ndarray, patch_prev: Optional[np.ndarray], motion_hist: List[float]) -> float:
        """Estimate target visibility in [0.06, 1.0] without labels (purely from patch dynamics)."""
        if patch_prev is None or len(motion_hist) < 3:
            return 1.0
        dp = np.linalg.norm(patch_t - patch_prev, axis=1)
        cur_m = float(np.mean(np.sort(dp)[-24:]))
        ref_m = max(0.5, float(np.percentile(motion_hist[-12:], 75)))
        # Sudden drop of active moving object patches while scene previously had motion -> likely behind 3D occluder!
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
        """Run forward Kalman-like latent belief filter over `(T, d_sub)` -> `(Z_belief, Uncert, Surprises)`."""
        T, d = Z_sub.shape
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

            # Surprise weighted by visibility: during occlusion, missing visual cues don't reset belief;
            # upon re-emergence (`vis -> 1.0`), mismatch with predicted latent immediately spikes surprise!
            err = Z_sub[t] - z_pred
            surprises[t] = vis * float(np.linalg.norm(err))

            R_eff = self.r_noise / (vis * vis)
            K = P_pred / (P_pred + R_eff)
            z = z_pred + K * err
            P_var = (1.0 - K) * P_pred
            Z_bel[t] = z
            uncert[t] = P_var

        return Z_bel, uncert, surprises
