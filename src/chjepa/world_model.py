"""Practical, Domain-Agnostic JEPA World Model Classes for User Applications.

Designed so developers and researchers can apply this JEPA implementation to their own
custom videos, sensor streams, robotics tasks, anomaly monitors, and control loops
without needing our simulator.

Classes:
  - `JEPAWorldModel`: Fit a causal, multimodal JEPA world model on custom RGB frames or
    arbitrary feature vectors `(obs, action, next_obs)`, predict single or K=16 multimodal
    futures, and run counterfactual `do(action)` rollouts.
  - `VideoPhysicsScorer`: Fit on normal videos (numpy arrays or `.mp4`/`.webm` files) and
    score physics violations, unexpected transitions, or occlusion surprises on new videos.
  - `ContinualWorldAgent`: Drop-in risk-aware lookahead controller with zero-backprop online
    adaptation (`CUSUM + EWRLS`) and long-term regime memory for custom environments.
"""

from __future__ import annotations

import csv
import glob
import math
import os
import wave
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
from PIL import Image

from .audio import AudioSpecEncoder
from .solver import OnlineEWRLS, RegimeMemorySlot
from .vision import (
    HighResDINOv2Backbone,
    OcclusionBeliefFilter,
    load_video_frames_ffmpeg,
    spatial_invariant_patch_feat,
)


def _load_user_video_input(item: Union[str, np.ndarray, Sequence[np.ndarray]], max_frames: int = 44, fps: int = 4) -> np.ndarray:
    """Load user video from `.mp4`/`.webm`/`.mov` path, directory of images, or `(T, H, W, 3)` array."""
    if isinstance(item, str):
        if os.path.isdir(item):
            imgs = sorted(
                glob.glob(os.path.join(item, "*.png"))
                + glob.glob(os.path.join(item, "*.jpg"))
                + glob.glob(os.path.join(item, "*.jpeg"))
            )
            if not imgs:
                raise FileNotFoundError(f"No PNG/JPG frames found in directory: {item}")
            return np.stack([np.asarray(Image.open(p).convert("RGB"), dtype=np.uint8) for p in imgs[:max_frames]], axis=0)
        return load_video_frames_ffmpeg(item, max_frames=max_frames, fps=fps, size=224)
    return np.asarray(item)


def load_wav_chunks(wav_path: str, n_chunks: int) -> List[np.ndarray]:
    """Load a user `.wav` audio file and split evenly into `n_chunks` aligned to video frames."""
    with wave.open(wav_path, "rb") as wf:
        sr = wf.getframerate()
        n_ch = wf.getnchannels()
        raw = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16).astype(np.float32) / 32768.0
    if n_ch > 1:
        raw = raw.reshape(-1, n_ch).mean(axis=1)
    if len(raw) < n_chunks:
        raw = np.pad(raw, (0, n_chunks - len(raw)))
    return [chunk for chunk in np.array_split(raw, max(1, n_chunks))]


class JEPAWorldModel:
    """General-purpose JEPA world model over custom RGB videos or feature/sensor streams."""

    def __init__(
        self,
        latent_dim: int = 24,
        n_particles: int = 16,
        use_vision_backbone: bool = False,
        use_audio: bool = False,
        spectral_bound: float = 0.995,
    ):
        self.latent_dim = int(latent_dim)
        self.n_particles = int(n_particles)
        self.use_vision_backbone = bool(use_vision_backbone)
        self.use_audio = bool(use_audio)
        self.spectral_bound = float(spectral_bound)

        self._backbone: Optional[HighResDINOv2Backbone] = None
        self._audio: Optional[AudioSpecEncoder] = AudioSpecEncoder() if use_audio else None

        self.mu_x: Optional[np.ndarray] = None
        self.U_causal: Optional[np.ndarray] = None
        self.A_lin: Optional[np.ndarray] = None
        self.B_lin: Optional[np.ndarray] = None
        self.b_lin: Optional[np.ndarray] = None
        self.bank_z: Optional[np.ndarray] = None
        self.bank_a: Optional[np.ndarray] = None
        self.bank_dz: Optional[np.ndarray] = None
        self.action_dim: int = 0

    def _get_backbone(self) -> HighResDINOv2Backbone:
        if self._backbone is None:
            self._backbone = HighResDINOv2Backbone()
        return self._backbone

    def featurize_sequence(
        self,
        obs_seq: Union[str, np.ndarray, Sequence[np.ndarray]],
        audio_seq: Optional[Union[str, Sequence[np.ndarray]]] = None,
        max_frames: int = 44,
        fps: int = 4,
    ) -> np.ndarray:
        """Convert user video file/image folder/RGB frames `(T, H, W, 3)` or feature vectors `(T, D)` into float64 features."""
        arr = _load_user_video_input(obs_seq, max_frames=max_frames, fps=fps)
        if arr.ndim == 4 and arr.shape[-1] == 3:
            bb = self._get_backbone()
            cls_s, pat_s = bb.encode_video_frames(arr.astype(np.uint8), batch_size=32)
            feats = np.stack(
                [spatial_invariant_patch_feat(pat_s[t], pat_s[max(0, t - 1)]) for t in range(len(pat_s))],
                axis=0,
            )
            feats = np.concatenate([feats, 0.35 * cls_s.astype(np.float64)], axis=1)
        elif arr.ndim == 2:
            feats = arr.astype(np.float64)
        else:
            raise ValueError(f"Expected video path, image folder, `(T, H, W, 3)` RGB frames, or `(T, D)` features; got shape {arr.shape}")

        if audio_seq is not None:
            if self._audio is None:
                self._audio = AudioSpecEncoder()
            chunks = load_wav_chunks(audio_seq, len(feats)) if isinstance(audio_seq, str) else list(audio_seq)
            aud_f = np.stack([self._audio.encode(w) for w in chunks[: len(feats)]], axis=0)
            feats = np.concatenate([feats, 0.25 * aud_f], axis=1)
        return feats

    def fit_videos(
        self,
        videos: Sequence[Union[str, np.ndarray, Sequence[np.ndarray]]],
        audio_paths: Optional[Sequence[Union[str, Sequence[np.ndarray]]]] = None,
    ) -> "JEPAWorldModel":
        """Convenience wrapper to fit directly on user `.mp4`/`.webm` file paths or frame folders."""
        return self.fit_sequences(videos, actions=None, audio_sequences=audio_paths)

    def fit_csv(
        self,
        csv_paths: Sequence[str],
        state_cols: Sequence[str],
        action_cols: Optional[Sequence[str]] = None,
    ) -> "JEPAWorldModel":
        """Fit directly on user CSV trajectory logs."""
        seqs, acts = [], []
        for cp in csv_paths:
            rows = list(csv.DictReader(open(cp, newline="", encoding="utf-8")))
            s = np.array([[float(r[c]) for c in state_cols] for r in rows], dtype=np.float64)
            seqs.append(s)
            if action_cols:
                a = np.array([[float(r[c]) for c in action_cols] for r in rows[:-1]], dtype=np.float64)
                acts.append(a)
        return self.fit_sequences(seqs, actions=acts if action_cols else None)

    def fit_sequences(
        self,
        sequences: Sequence[Union[np.ndarray, Sequence[np.ndarray]]],
        actions: Optional[Sequence[np.ndarray]] = None,
        audio_sequences: Optional[Sequence[Sequence[np.ndarray]]] = None,
    ) -> "JEPAWorldModel":
        """Fit causal temporal-delta subspace, spectral-clamped dynamics, & conditional Kernel-CME bank."""
        feat_seqs: List[np.ndarray] = []
        for idx, seq in enumerate(sequences):
            aud = audio_sequences[idx] if audio_sequences is not None else None
            feat_seqs.append(self.featurize_sequence(seq, aud))

        X = np.concatenate(feat_seqs, axis=0)
        self.mu_x = X.mean(axis=0)
        dX = np.concatenate([fs[1:] - fs[:-1] for fs in feat_seqs if len(fs) > 1], axis=0)
        _, _, Vt = np.linalg.svd(dX, full_matrices=False)
        d = min(self.latent_dim, Vt.shape[0], X.shape[1])
        self.latent_dim = d
        self.U_causal = Vt[:d].T

        Z_seqs = [(fs - self.mu_x[None, :]) @ self.U_causal for fs in feat_seqs]

        zt_l, dz_l, act_l = [], [], []
        self.action_dim = 0
        if actions is not None and len(actions) > 0:
            a0 = np.asarray(actions[0], dtype=np.float64)
            self.action_dim = 1 if a0.ndim == 1 else a0.shape[1]

        for idx, Z in enumerate(Z_seqs):
            for t in range(len(Z) - 1):
                zt_l.append(Z[t])
                dz_l.append(Z[t + 1] - Z[t])
                if actions is not None:
                    at = np.asarray(actions[idx][t], dtype=np.float64).ravel()
                    act_l.append(at)

        self.bank_z = np.stack(zt_l, axis=0)
        self.bank_dz = np.stack(dz_l, axis=0)
        self.bank_a = np.stack(act_l, axis=0) if act_l else None

        if self.bank_a is not None:
            X_in = np.concatenate([self.bank_z, self.bank_a, np.ones((len(self.bank_z), 1))], axis=1)
        else:
            X_in = np.concatenate([self.bank_z, np.ones((len(self.bank_z), 1))], axis=1)

        W = np.linalg.solve(X_in.T @ X_in + 4.0 * np.eye(X_in.shape[1]), X_in.T @ (self.bank_z + self.bank_dz))
        self.A_lin = W[:d, :].T
        ev = float(np.max(np.abs(np.linalg.eigvals(self.A_lin))))
        if ev > self.spectral_bound:
            self.A_lin *= self.spectral_bound / ev
        self.B_lin = W[d : d + self.action_dim, :].T if self.bank_a is not None else None
        self.b_lin = W[-1, :]
        return self

    def encode(
        self,
        obs_seq: Union[np.ndarray, Sequence[np.ndarray]],
        audio_seq: Optional[Sequence[np.ndarray]] = None,
    ) -> np.ndarray:
        assert self.mu_x is not None and self.U_causal is not None, "Call fit_sequences() first."
        fs = self.featurize_sequence(obs_seq, audio_seq)
        return (fs - self.mu_x[None, :]) @ self.U_causal

    def rollout(
        self,
        z0: np.ndarray,
        steps: int,
        actions: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Spectral-clamped deterministic latent rollout `(steps + 1, latent_dim)`."""
        assert self.A_lin is not None and self.b_lin is not None
        z = np.asarray(z0, dtype=np.float64).ravel().copy()
        out = [z.copy()]
        for t in range(steps):
            z_nxt = self.A_lin @ z + self.b_lin
            if self.B_lin is not None and actions is not None:
                a_t = np.asarray(actions[t], dtype=np.float64).ravel()
                z_nxt = z_nxt + (self.B_lin @ a_t)
            z = z_nxt
            out.append(z.copy())
        return np.stack(out, axis=0)

    def rollout_multimodal(
        self,
        z0: np.ndarray,
        steps: int,
        actions: Optional[np.ndarray] = None,
        n_particles: Optional[int] = None,
        bandwidth: float = 1.0,
        seed: int = 0,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Sample K coherent multimodal future trajectories via Conditional Kernel-CME."""
        assert self.bank_z is not None and self.bank_dz is not None
        rng = np.random.default_rng(seed)
        K = int(n_particles or self.n_particles)
        trajs = np.zeros((K, steps + 1, self.latent_dim), dtype=np.float64)
        trajs[:, 0, :] = np.asarray(z0, dtype=np.float64).ravel()[None, :]

        for k in range(K):
            z = trajs[k, 0].copy()
            for t in range(steps):
                d2 = np.sum((self.bank_z - z[None, :]) ** 2, axis=1)
                if self.bank_a is not None and actions is not None:
                    a_t = np.asarray(actions[t], dtype=np.float64).ravel()
                    d2 = d2 + 4.0 * np.sum((self.bank_a - a_t[None, :]) ** 2, axis=1)
                nn = min(12, len(d2))
                idx = np.argpartition(d2, nn - 1)[:nn]
                lg = -0.5 * (d2[idx] - d2[idx].min()) / max(bandwidth, 1e-4)
                p = np.exp(lg)
                p /= max(p.sum(), 1e-12)
                pick = int(rng.choice(idx, p=p))
                z = 0.90 * (z + self.bank_dz[pick]) + 0.10 * (self.bank_z[pick] + self.bank_dz[pick])
                trajs[k, t + 1] = z
        return trajs, np.full(K, 1.0 / K, dtype=np.float64)

    def counterfactual(
        self,
        z0: np.ndarray,
        do_actions_a: np.ndarray,
        do_actions_b: np.ndarray,
    ) -> Dict[str, Any]:
        """Compare two counterfactual action sequences from the exact same initial latent `z0`."""
        traj_a = self.rollout(z0, len(do_actions_a), actions=do_actions_a)
        traj_b = self.rollout(z0, len(do_actions_b), actions=do_actions_b)
        div = np.linalg.norm(traj_a - traj_b, axis=1)
        return {
            "traj_a": traj_a,
            "traj_b": traj_b,
            "latent_divergence_per_step": div,
            "final_divergence": float(div[-1]),
        }


class VideoPhysicsScorer:
    """Practical physics-violation & occlusion-surprise scorer for custom user videos."""

    def __init__(self, latent_dim: int = 32, horizon_jump: int = 4, fps: int = 4, max_frames: int = 44):
        self.latent_dim = int(latent_dim)
        self.horizon_jump = int(horizon_jump)
        self.fps = int(fps)
        self.max_frames = int(max_frames)
        self._bb: Optional[HighResDINOv2Backbone] = None
        self.mu: Optional[np.ndarray] = None
        self.U: Optional[np.ndarray] = None
        self.A1: Optional[np.ndarray] = None
        self.Ak: Optional[np.ndarray] = None
        self.occ_filter = OcclusionBeliefFilter(d_sub=latent_dim)

    def _encode_video(self, video_or_path: Union[str, np.ndarray]) -> Tuple[np.ndarray, np.ndarray]:
        if self._bb is None:
            self._bb = HighResDINOv2Backbone()
        frames = _load_user_video_input(video_or_path, max_frames=self.max_frames, fps=self.fps)
        cls_s, pat_s = self._bb.encode_video_frames(frames.astype(np.uint8), batch_size=32)
        feats, mot_e = self._bb.compute_motion_salience_features(cls_s, pat_s)
        vis = np.ones(len(frames), dtype=np.float64)
        mh: List[float] = []
        for t in range(1, len(frames)):
            mh.append(float(mot_e[t]))
            vis[t] = OcclusionBeliefFilter.estimate_visibility(pat_s[t], pat_s[t - 1], mh)
        return feats, vis

    def fit_normal_videos(self, videos: Sequence[Union[str, np.ndarray]]) -> "VideoPhysicsScorer":
        """Fit dynamics strictly on physically plausible / normal videos."""
        enc = [self._encode_video(v)[0] for v in videos]
        X = np.concatenate(enc, axis=0)
        self.mu = X.mean(axis=0)
        _, _, Vt = np.linalg.svd(X - self.mu[None, :], full_matrices=False)
        d = min(self.latent_dim, Vt.shape[0], X.shape[1])
        self.latent_dim = d
        self.U = Vt[:d].T

        Z1t, Z1n, Zkt, Zkn = [], [], [], []
        k = self.horizon_jump
        for f in enc:
            Z = (f - self.mu[None, :]) @ self.U
            Z1t.append(Z[:-1]); Z1n.append(Z[1:])
            if len(Z) > k:
                Zkt.append(Z[:-k]); Zkn.append(Z[k:])
        Z1t_m, Z1n_m = np.concatenate(Z1t), np.concatenate(Z1n)
        self.A1 = np.linalg.solve(Z1t_m.T @ Z1t_m + 6.0 * np.eye(d), Z1t_m.T @ Z1n_m).T
        if Zkt:
            Zkt_m, Zkn_m = np.concatenate(Zkt), np.concatenate(Zkn)
            self.Ak = np.linalg.solve(Zkt_m.T @ Zkt_m + 6.0 * np.eye(d), Zkt_m.T @ Zkn_m).T
        else:
            self.Ak = self.A1.copy()
        return self

    def score_video(self, video_or_path: Union[str, np.ndarray]) -> Dict[str, Any]:
        """Return occlusion-aware physics surprise score (higher = stronger violation / anomaly)."""
        assert self.mu is not None and self.U is not None and self.A1 is not None and self.Ak is not None
        feats, vis = self._encode_video(video_or_path)
        Z = (feats - self.mu[None, :]) @ self.U
        k = self.horizon_jump
        ek = [float(np.linalg.norm(Z[t + k] - (self.Ak @ Z[t]))) for t in range(max(1, len(Z) - k))] if len(Z) > k else [0.0]
        _, _, surp = self.occ_filter.filter_trajectory(Z, self.A1, np.zeros(len(Z[0])), vis)
        score = 0.55 * float(np.max(surp)) + 0.45 * float(np.percentile(ek, 95))
        return {
            "surprise_score": round(score, 4),
            "peak_frame_surprise": round(float(np.max(surp)), 4),
            "per_frame_surprise": surp.tolist(),
            "estimated_visibility": vis.tolist(),
        }


class ContinualWorldAgent:
    """Drop-in risk-sensitive lookahead controller with CUSUM shift detection & long-term memory
    for arbitrary user vector-state + discrete-action environments.
    """

    def __init__(
        self,
        state_dim: int,
        n_actions: int,
        action_vectors: np.ndarray,
        horizon: int = 8,
        cvar_weight: float = 0.28,
        forget: float = 0.94,
    ):
        self.state_dim = int(state_dim)
        self.n_actions = int(n_actions)
        self.action_vectors = np.asarray(action_vectors, dtype=np.float64)
        self.horizon = int(horizon)
        self.cvar_weight = float(cvar_weight)
        d_act = self.action_vectors.shape[1]

        self.rls_dyn = OnlineEWRLS(state_dim + d_act + 1, state_dim, forget=forget, reg=2.0)
        self.ema_surp = 0.25
        self.cusum_stat = 0.0
        self.shift_count = 0
        self.memory: List[RegimeMemorySlot] = []

    def fit_offline(self, transitions: Sequence[Tuple[np.ndarray, int, np.ndarray]]) -> "ContinualWorldAgent":
        X, Y = [], []
        for s, a, sn in transitions:
            av = self.action_vectors[int(a)]
            X.append(np.concatenate([np.asarray(s, dtype=np.float64), av, [1.0]]))
            Y.append(np.asarray(sn, dtype=np.float64) - np.asarray(s, dtype=np.float64))
        Xm, Ym = np.stack(X), np.stack(Y)
        self.rls_dyn.W = np.linalg.solve(Xm.T @ Xm + 1.5 * np.eye(Xm.shape[1]), Xm.T @ Ym)
        return self

    def save_regime(self, signature: np.ndarray, label: str = "regime") -> None:
        sig = np.asarray(signature, dtype=np.float64).ravel()
        self.memory.append(
            RegimeMemorySlot(
                regime_id=len(self.memory),
                label=label,
                visual_sig=sig,
                W_dyn=self.rls_dyn.W.copy(),
                dyn_scales=np.ones(2),
                spill_rad_est=0.0,
            )
        )

    def recall_regime(self, signature: np.ndarray, max_dist: float = 1.5) -> bool:
        if not self.memory:
            return False
        sig = np.asarray(signature, dtype=np.float64).ravel()
        best = min(self.memory, key=lambda sl: float(np.linalg.norm(sl.visual_sig - sig)))
        if float(np.linalg.norm(best.visual_sig - sig)) < max_dist:
            self.rls_dyn.W = best.W_dyn.copy()
            return True
        return False

    def select_action(
        self,
        state: np.ndarray,
        reward_fn: Callable[[np.ndarray, int], float],
        risk_fn: Optional[Callable[[np.ndarray], bool]] = None,
        candidate_sequences: Optional[Sequence[Sequence[int]]] = None,
    ) -> int:
        s0 = np.asarray(state, dtype=np.float64).ravel()
        seqs = candidate_sequences or [[a] * self.horizon for a in range(self.n_actions)]
        best_sc = -1e12
        best_a = 0
        for seq in seqs:
            s = s0.copy()
            s_hi = s0.copy()
            ret_n, ret_t = 0.0, 0.0
            disc = 1.0
            for h in range(min(self.horizon, len(seq))):
                a = int(seq[h])
                x_in = np.concatenate([s, self.action_vectors[a], [1.0]])
                ds, var = self.rls_dyn.predict(x_in)
                sig = math.sqrt(max(0.0, var)) * 0.25
                s = s + ds
                s_hi = s_hi + (ds * (1.0 + sig))
                r_n = float(reward_fn(s, a)) - (25.0 if (risk_fn and risk_fn(s)) else 0.0)
                r_t = float(reward_fn(s_hi, a)) - (30.0 if (risk_fn and risk_fn(s_hi)) else 0.0)
                ret_n += disc * r_n
                ret_t += disc * r_t
                disc *= 0.94
            sc = (1.0 - self.cvar_weight) * ret_n + self.cvar_weight * ret_t
            if sc > best_sc:
                best_sc = sc
                best_a = int(seq[0])
        return best_a

    def observe(self, state: np.ndarray, action: int, next_state: np.ndarray) -> float:
        s = np.asarray(state, dtype=np.float64).ravel()
        sn = np.asarray(next_state, dtype=np.float64).ravel()
        x_in = np.concatenate([s, self.action_vectors[int(action)], [1.0]])
        err = self.rls_dyn.update(x_in, sn - s)
        surp = float(np.linalg.norm(err))
        self.ema_surp = 0.92 * self.ema_surp + 0.08 * min(surp, 5.0)
        if surp > max(0.25, 2.2 * self.ema_surp):
            self.cusum_stat += surp - 1.4 * self.ema_surp
            if self.cusum_stat > 0.8:
                self.rls_dyn.soft_reset(0.25)
                self.cusum_stat = 0.0
                self.shift_count += 1
        else:
            self.cusum_stat = max(0.0, 0.85 * self.cusum_stat)
        return surp
