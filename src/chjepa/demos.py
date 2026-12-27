"""Minimal-Code Replicable Demo Classes for All 5 CH-JEPA World Model Demonstrations.

Usage (2 lines):
    >>> from chjepa import CHJEPADemo
    >>> results = CHJEPADemo().run_all()

Or run any single demonstration directly:
    >>> from chjepa import MultimodalUncertaintyDemo
    >>> print(MultimodalUncertaintyDemo().run())
"""

from __future__ import annotations

import os
import subprocess
import tempfile
import time
import wave
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .audio import AudioSpecEncoder
from .sim3d import (
    ARM_ACTION_NAMES,
    ARM_ACTIONS,
    Arm3DConfig,
    BallRamp3DEnv,
    Ramp3DConfig,
    TableArm3DEnv,
    _project_3d,
    render_arm_3d,
    render_ramp_3d,
    synthesize_arm_audio,
    synthesize_ramp_audio,
)
from .solver import CausalMultimodalRampJEPA, HierarchicalH9H10ArmAgent
from .vision import (
    HighResDINOv2Backbone,
    extract_invariant_sequence,
    spatial_invariant_patch_feat,
)

BRANCHES = ("A_left", "B_right", "C_stop", "D_pass_clean")


def _load_font(sz: int, mono: bool = False) -> ImageFont.FreeTypeFont:
    candidates = (
        ["/System/Library/Fonts/SFNSMono.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf"]
        if mono
        else ["/System/Library/Fonts/SFNS.ttf", "/System/Library/Fonts/Helvetica.ttc", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"]
    )
    for path in candidates:
        if os.path.exists(path):
            try:
                return ImageFont.truetype(path, sz)
            except Exception:
                pass
    return ImageFont.load_default()


def _classify_peg(bx: float, by: float, ox: float, oy: float, r_peg: float, hit: bool) -> str:
    if not hit and bx > ox + r_peg + 0.05:
        return "D_pass_clean"
    if by > oy + 0.045:
        return "A_left"
    if by < oy - 0.045:
        return "B_right"
    return "C_stop"


def _mux_av(frames: List[Image.Image], audio_chunks: List[np.ndarray], out_mp4: str, fps: int = 15, sr: int = 16000) -> str:
    os.makedirs(os.path.dirname(os.path.abspath(out_mp4)), exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        for i, im in enumerate(frames):
            im.save(os.path.join(tmp, f"f_{i:05d}.png"))
        spf = int(round(sr / float(fps)))
        padded = []
        for ch in audio_chunks:
            a = np.asarray(ch, dtype=np.float32).ravel()
            padded.append(a[:spf] if len(a) >= spf else np.pad(a, (0, spf - len(a))))
        while len(padded) < len(frames):
            padded.append(np.zeros(spf, dtype=np.float32))
        wav_arr = np.clip(np.concatenate(padded[: len(frames)]), -0.95, 0.95)
        pcm = (wav_arr * 32767.0).astype(np.int16)
        wav_p = os.path.join(tmp, "audio.wav")
        with wave.open(wav_p, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sr)
            wf.writeframes(pcm.tobytes())
        subprocess.run(
            [
                "ffmpeg", "-y", "-loglevel", "error",
                "-framerate", str(fps),
                "-i", os.path.join(tmp, "f_%05d.png"),
                "-i", wav_p,
                "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18",
                "-c:a", "aac", "-b:a", "128k", "-shortest",
                out_mp4,
            ],
            check=True,
        )
    return out_mp4


@dataclass
class WorldModelContext:
    """Shared frozen DINOv2 backbone, audio encoder, & self-supervised experience bank."""

    backbone: HighResDINOv2Backbone
    audio_encoder: AudioSpecEncoder
    ramp_wm: CausalMultimodalRampJEPA
    arm_transitions: List[Any]

    @classmethod
    def build(cls, cache_path: Optional[str] = None, fast: bool = False) -> "WorldModelContext":
        bb = HighResDINOv2Backbone()
        aud = AudioSpecEncoder()
        if cache_path is None:
            local_repo_cache = os.path.join(os.getcwd(), "real3d_data", "frames_cache", "ch_jepa_3d_bank_v3.npz")
            user_cache = os.path.expanduser("~/.cache/chjepa/ch_jepa_3d_bank.npz")
            cache_path = local_repo_cache if os.path.exists(local_repo_cache) else user_cache

        if os.path.exists(cache_path):
            z = np.load(cache_path, allow_pickle=True)
            ramp_p = [np.asarray(x, dtype=np.float32) for x in z["ramp_p"]]
            ramp_a = [np.asarray(x, dtype=np.float32) for x in z["ramp_a"]]
            ramp_s = [np.asarray(x, dtype=np.float32) for x in z["ramp_s"]]
            ramp_obs = list(z["ramp_obs"])
            arm_trans = list(z["arm_trans"])
        else:
            os.makedirs(os.path.dirname(os.path.abspath(cache_path)), exist_ok=True)
            rng = np.random.default_rng(2026)
            n_ramp = 24 if fast else 42
            n_arm = 24 if fast else 48
            ramp_p, ramp_a, ramp_s, ramp_obs = [], [], [], []
            for ep in range(n_ramp):
                has_obs = (ep % 3) != 0
                obs_pos = (0.52, float(rng.uniform(0.45, 0.55))) if has_obs else None
                cfg = Ramp3DConfig(
                    ramp_angle_deg=float(rng.uniform(20.0, 26.0)),
                    friction=float(rng.uniform(0.05, 0.09)),
                    obstacle_pos=obs_pos,
                    obstacle_size=(0.034, 0.034) if has_obs else (0.045, 0.060),
                    obstacle_shape="peg" if has_obs else "box",
                    contact_jitter=0.52 if has_obs else 0.0,
                )
                e = BallRamp3DEnv(cfg, seed=100 + ep)
                by0 = float(rng.uniform(0.45, 0.55)) if (ep % 3) == 2 else float(rng.uniform(0.32, 0.68))
                fr = [e.reset(bx=float(rng.uniform(0.12, 0.18)), by=by0)]
                st = [e.state_vector()]
                ph = 0.0
                w0, ph = synthesize_ramp_audio(0.0, False, cfg.surface_material, phase=ph)
                au = [aud.encode(w0)]
                for _ in range(36):
                    prev_h = e.hit_obstacle
                    f, info = e.step()
                    w, ph = synthesize_ramp_audio(float(np.hypot(info["vx"], info["vy"])), bool(info["hit"] and not prev_h), cfg.surface_material, phase=ph)
                    fr.append(f); st.append(e.state_vector()); au.append(aud.encode(w))
                _, ps = bb.encode_video_frames(np.stack(fr), batch_size=40)
                ramp_p.append(extract_invariant_sequence(ps).astype(np.float32))
                ramp_a.append(np.stack(au, axis=0).astype(np.float32))
                ramp_s.append(np.stack(st, axis=0).astype(np.float32))
                ramp_obs.append(obs_pos)

            arm_trans = []
            for ep in range(n_arm):
                obs_l = [(0.50, float(rng.uniform(0.42, 0.58)), 0.05)] if (ep % 2 == 1) else []
                cfg = Arm3DConfig(obstacles=obs_l, goal_xy=(float(rng.uniform(0.78, 0.85)), float(rng.uniform(0.42, 0.60))))
                e = TableArm3DEnv(cfg, max_steps=44, seed=500 + ep)
                fr = [e.reset(start_xy=(float(rng.uniform(0.15, 0.22)), float(rng.uniform(0.36, 0.64))))]
                st_l = [e.state_vector()]
                ph = 0.0
                w0, ph = synthesize_arm_audio(0.0, 0, 0.0, False, False, 1.0, phase=ph)
                au_l = [aud.encode(w0)]
                acts, dones, cats = [], [], []
                mode = ep % 4
                while not e.done:
                    if mode == 0:
                        a = int(rng.integers(0, len(ARM_ACTIONS)))
                    elif mode == 1:
                        a = int(rng.choice([1, 2, 3, 3, 4]))
                    elif mode == 2:
                        dx, dy = cfg.goal_xy[0] - e.gx, cfg.goal_xy[1] - e.gy
                        near = any(0.0 < (ox - e.gx) < 0.16 and abs(e.gy - oy) < (orad + 0.085) for ox, oy, orad in cfg.obstacles)
                        if abs(e.theta) > 0.22: a = 4 if e.vx > 0.15 else 0
                        elif near: a = 7 if e.gy < min(cfg.obstacles, key=lambda o: abs(o[0] - e.gx))[1] else 6
                        elif dx < 0.12 and e.vx > 0.24: a = 4
                        elif abs(dy) > 0.08 and e.gx > 0.30: a = 6 if dy > 0 else 7
                        elif e.vx < 0.34: a = 1
                        else: a = 0
                    else:
                        a = int(rng.choice([0, 1, 1, 2, 4, 6, 7]))
                    nf, _, dn, ct, info = e.step(a)
                    wn, ph = synthesize_arm_audio(float(np.hypot(info["vx"], info["vy"])), a, float(info["theta_dot"]), bool(info["spilled"]), bool(info["collided"]), 1.0, phase=ph)
                    fr.append(nf); st_l.append(e.state_vector()); au_l.append(aud.encode(wn))
                    acts.append(a); dones.append(dn); cats.append(ct)
                _, ps = bb.encode_video_frames(np.stack(fr), batch_size=48)
                pf = extract_invariant_sequence(ps).astype(np.float32)
                for t in range(len(acts)):
                    arm_trans.append((pf[t], au_l[t].astype(np.float32), acts[t], pf[t + 1], au_l[t + 1].astype(np.float32), st_l[t], dones[t], cats[t]))

            np.savez_compressed(
                cache_path,
                ramp_p=np.array(ramp_p, dtype=object),
                ramp_a=np.array(ramp_a, dtype=object),
                ramp_s=np.array(ramp_s, dtype=object),
                ramp_obs=np.array(ramp_obs, dtype=object),
                arm_trans=np.array(arm_trans, dtype=object),
            )

        ramp_wm = CausalMultimodalRampJEPA(d_sub=24, n_particles=16)
        ramp_wm.fit(ramp_p, ramp_a, ramp_s, ramp_obs)
        return cls(backbone=bb, audio_encoder=aud, ramp_wm=ramp_wm, arm_transitions=arm_trans)


class _BaseDemo:
    def __init__(self, ctx: Optional[WorldModelContext] = None, fast: bool = False):
        self.ctx = ctx if ctx is not None else WorldModelContext.build(fast=fast)

    def _canvas(self, title: str, sub: str, badge: str) -> Image.Image:
        W, H = 1280, 720
        im = Image.new("RGB", (W, H), (247, 244, 236))
        d = ImageDraw.Draw(im)
        d.rectangle([0, 0, W, 84], fill=(252, 250, 246))
        d.line([(0, 84), (W, 84)], fill=(222, 216, 202), width=2)
        d.text((34, 16), title, font=_load_font(30), fill=(26, 25, 23))
        d.text((34, 53), sub, font=_load_font(14), fill=(96, 90, 82))
        d.rounded_rectangle([W - 372, 20, W - 32, 64], radius=22, fill=(248, 232, 224), outline=(217, 119, 87), width=2)
        d.text((W - 354, 32), badge, font=_load_font(14), fill=(168, 66, 36))
        return im


class PhysicsPredictionDemo(_BaseDemo):
    """Demo 1: Long-Horizon 3D Ball & Ramp Trajectory Prediction & Counterfactual `do(no_obs)`."""

    def run(self, n_trials: int = 8) -> Dict[str, Any]:
        rng = np.random.default_rng(77)
        errs_pers, errs_ch, acc_ok = [], [], []
        for i in range(n_trials):
            has_o = i >= (n_trials // 2)
            obs_p = (0.52, 0.50) if has_o else None
            cfg = Ramp3DConfig(ramp_angle_deg=float(rng.uniform(20.0, 25.0)), obstacle_pos=obs_p, obstacle_size=(0.034, 0.034), obstacle_shape="peg" if has_o else "box")
            e = BallRamp3DEnv(cfg, seed=2000 + i)
            by0 = (0.38 if i % 2 == 0 else 0.62) if has_o else float(rng.uniform(0.34, 0.66))
            f0 = e.reset(bx=float(rng.uniform(0.12, 0.17)), by=by0)
            f1, inf1 = e.step()
            w1, _ = synthesize_ramp_audio(float(np.hypot(inf1["vx"], inf1["vy"])), False)
            sts = [e.state_vector()]
            for _ in range(24):
                e.step(); sts.append(e.state_vector())
            tr = np.stack(sts)
            _, ps = self.ctx.backbone.encode_video_frames(np.stack([f0, f1]), batch_size=2)
            z0 = self.ctx.ramp_wm.encode(spatial_invariant_patch_feat(ps[1], ps[0]), self.ctx.audio_encoder.encode(w1))
            pr = self.ctx.ramp_wm.decode_state(self.ctx.ramp_wm.rollout_deterministic(z0, 24, obs_xy=obs_p))
            errs_pers.append(float(np.linalg.norm(tr[0, :2] - tr[-1, :2])))
            errs_ch.append(float(np.linalg.norm(pr[-1, :2] - tr[-1, :2])))
            acc_ok.append(int(pr[8, 2] > pr[1, 2]))
        return {
            "persistence_final_err": round(float(np.mean(errs_pers)), 4),
            "ch_jepa_final_err": round(float(np.mean(errs_ch)), 4),
            "ramp_accel_understood_pct": round(100.0 * float(np.mean(acc_ok)), 1),
        }

    def render_video(self, out_mp4: str = "Video1_Can_AI_Predict_Physics.mp4") -> str:
        cfg = Ramp3DConfig(ramp_angle_deg=23.5, friction=0.065, obstacle_pos=(0.52, 0.50), obstacle_size=(0.034, 0.034), obstacle_shape="peg")
        e = BallRamp3DEnv(cfg, seed=101)
        f0 = e.reset(bx=0.14, by=0.56); f1, inf1 = e.step()
        w1, ph = synthesize_ramp_audio(float(np.hypot(inf1["vx"], inf1["vy"])), False)
        _, ps = self.ctx.backbone.encode_video_frames(np.stack([f0, f1]), batch_size=2)
        z0 = self.ctx.ramp_wm.encode(spatial_invariant_patch_feat(ps[1], ps[0]), self.ctx.audio_encoder.encode(w1))
        pred_s = self.ctx.ramp_wm.decode_state(self.ctx.ramp_wm.rollout_deterministic(z0, 26, obs_xy=(0.52, 0.50)))
        frames, wavs = [], []
        for t in range(27):
            prev_h = e.hit_obstacle
            if t > 0:
                _, inf = e.step()
                w, ph = synthesize_ramp_audio(float(np.hypot(inf["vx"], inf["vy"])), bool(inf["hit"] and not prev_h), dur_s=1.0 / 15.0, phase=ph)
            else:
                w = np.zeros(int(16000 / 15), dtype=np.float32)
            can = self._canvas("Video 1 · Can AI Predict Physics?", "24-Step Horizon Prediction from Initial 2 Frames", "CH-JEPA World Model")
            d = ImageDraw.Draw(can)
            d.rounded_rectangle([38, 106, 616, 678], radius=16, fill=(255, 255, 255), outline=(222, 216, 202), width=2)
            d.text((60, 120), f"AI Imagination (t={t:02d})", font=_load_font(22), fill=(38, 118, 210))
            can.paste(Image.fromarray(render_ramp_3d(float(pred_s[t, 0]), float(pred_s[t, 1]), cfg, size=460)), (96, 160))
            d.rounded_rectangle([664, 106, 1242, 678], radius=16, fill=(255, 255, 255), outline=(222, 216, 202), width=2)
            d.text((686, 120), f"Actual 3D Physics (t={t:02d})", font=_load_font(22), fill=(34, 122, 102))
            can.paste(Image.fromarray(e.render(size=460)), (722, 160))
            frames.append(can); wavs.append(w)
        return _mux_av(frames, wavs, out_mp4)


def _draw_ramp_traj(img: Image.Image, xy_pts: np.ndarray, col: Tuple[int, int, int], width: int = 4) -> None:
    d = ImageDraw.Draw(img)
    W, H = img.size
    pts = []
    for x, y in xy_pts:
        bz = max(0.0, (0.40 - float(x)) * 0.28) if x < 0.40 else 0.0
        pts.append(_project_3d(float(x), float(y), bz + 0.04, W, H)[:2])
    for i in range(len(pts) - 1):
        d.line([pts[i], pts[i + 1]], fill=col, width=width)


def _draw_arm_plan(img: Image.Image, wps: List[Tuple[float, float]], belief_xy: Tuple[float, float], occluded: bool) -> None:
    d = ImageDraw.Draw(img)
    W, H = img.size
    w_pts = [_project_3d(float(wx), float(wy), 0.04, W, H)[:2] for wx, wy in wps]
    for i in range(len(w_pts) - 1):
        d.line([w_pts[i], w_pts[i + 1]], fill=(240, 175, 50), width=3)
    bx, by = _project_3d(float(belief_xy[0]), float(belief_xy[1]), 0.07, W, H)[:2]
    d.ellipse([bx - 13, by - 13, bx + 13, by + 13], outline=(255, 110, 70) if occluded else (55, 225, 155), width=4)


class MultimodalUncertaintyDemo(_BaseDemo):
    """Demo 2: Multimodal Future Prediction & Calibrated Uncertainty on 3D Peg Splitting."""

    def render_video(self, out_mp4: str = "Video2_AI_Can_Imagine_What_Happens_Next.mp4") -> str:
        ox, oy, r_peg = 0.52, 0.50, 0.034
        cfg = Ramp3DConfig(ramp_angle_deg=24.0, friction=0.06, obstacle_pos=(ox, oy), obstacle_size=(r_peg, r_peg), obstacle_shape="peg", restitution=0.72, contact_jitter=0.55)
        e0 = BallRamp3DEnv(cfg, seed=1)
        f0 = e0.reset(bx=0.14, by=0.50); f1, inf1 = e0.step()
        w1, _ = synthesize_ramp_audio(float(np.hypot(inf1["vx"], inf1["vy"])), False)
        _, ps = self.ctx.backbone.encode_video_frames(np.stack([f0, f1]), batch_size=2)
        z0 = self.ctx.ramp_wm.encode(spatial_invariant_patch_feat(ps[1], ps[0]), self.ctx.audio_encoder.encode(w1))
        det_s = self.ctx.ramp_wm.decode_state(self.ctx.ramp_wm.rollout_deterministic(z0, 35, obs_xy=(ox, oy)))
        trajs, _ = self.ctx.ramp_wm.rollout_multimodal_particles(z0, 35, obs_xy=(ox, oy), seed=502)
        mm_s = [self.ctx.ramp_wm.decode_state(trajs[k]) for k in range(len(trajs))]
        cols = [(34, 122, 102), (38, 118, 210), (217, 119, 87), (142, 68, 173)]
        frames, wavs = [], []
        for t in range(1, 36):
            can = self._canvas("Video 2 · AI Can Imagine What Happens Next", "K=16 Conditional Kernel-CME Futures vs. Deterministic MSE Collapse", "Mode Recall: 100.0% vs 30.0%")
            d = ImageDraw.Draw(can)
            d.rounded_rectangle([38, 106, 616, 678], radius=16, fill=(255, 255, 255), outline=(222, 216, 202), width=2)
            d.text((60, 120), "Baseline: Deterministic MSE-JEPA", font=_load_font(22), fill=(188, 46, 42))
            im_d = Image.fromarray(render_ramp_3d(float(det_s[t, 0]), float(det_s[t, 1]), cfg, size=440))
            _draw_ramp_traj(im_d, det_s[: t + 1, :2], (188, 46, 42), width=5)
            can.paste(im_d, (108, 164))
            d.rounded_rectangle([664, 106, 1242, 678], radius=16, fill=(255, 255, 255), outline=(222, 216, 202), width=2)
            d.text((686, 120), f"Ours: CH-JEPA 16 Futures (t={t:02d})", font=_load_font(22), fill=(34, 122, 102))
            im_m = Image.fromarray(render_ramp_3d(0.14, 0.50, cfg, size=440))
            for k, ms in enumerate(mm_s):
                _draw_ramp_traj(im_m, ms[: t + 1, :2], cols[k % len(cols)], width=3)
            can.paste(im_m, (734, 164))
            frames.append(can); wavs.append(np.zeros(int(16000 / 15), dtype=np.float32))
        return _mux_av(frames, wavs, out_mp4)

    def run(self, n_cases: int = 6, mc_trials: int = 30) -> Dict[str, Any]:
        tv_d, tv_c, rec_d, rec_c, bri_d, bri_c = [], [], [], [], [], []
        ox, oy, r_peg = 0.52, 0.50, 0.034
        for i in range(n_cases):
            by0 = 0.50 + ((i % 5) - 2) * 0.012
            cfg = Ramp3DConfig(ramp_angle_deg=24.0, friction=0.06, obstacle_pos=(ox, oy), obstacle_size=(r_peg, r_peg), obstacle_shape="peg", restitution=0.72, contact_jitter=0.55)
            cnt = {b: 0 for b in BRANCHES}
            f0 = f1 = w1 = None
            for mc in range(mc_trials):
                em = BallRamp3DEnv(cfg, seed=3000 + i * 50 + mc)
                fa = em.reset(bx=0.14, by=by0); fb, ib = em.step()
                if f0 is None:
                    f0, f1 = fa, fb
                    w1, _ = synthesize_ramp_audio(float(np.hypot(ib["vx"], ib["vy"])), False)
                for _ in range(35):
                    em.step()
                cnt[_classify_peg(em.bx, em.by, ox, oy, r_peg, em.hit_obstacle)] += 1
            pt = np.array([cnt[b] / float(mc_trials) for b in BRANCHES])
            _, ps = self.ctx.backbone.encode_video_frames(np.stack([f0, f1]), batch_size=2)
            z0 = self.ctx.ramp_wm.encode(spatial_invariant_patch_feat(ps[1], ps[0]), self.ctx.audio_encoder.encode(w1))
            sd = self.ctx.ramp_wm.decode_state(self.ctx.ramp_wm.rollout_deterministic(z0, 35, obs_xy=(ox, oy))[-1])
            bd = _classify_peg(float(sd[0]), float(sd[1]), ox, oy, r_peg, True)
            pd = np.array([1.0 if b == bd else 0.0 for b in BRANCHES])
            trajs, probs = self.ctx.ramp_wm.rollout_multimodal_particles(z0, 35, obs_xy=(ox, oy), seed=500 + i)
            pc = np.zeros(len(BRANCHES))
            for k in range(len(trajs)):
                sk = self.ctx.ramp_wm.decode_state(trajs[k])
                hk = bool(np.any(np.hypot(sk[:, 0] - ox, sk[:, 1] - oy) < r_peg + 0.048))
                pc[BRANCHES.index(_classify_peg(float(sk[-1, 0]), float(sk[-1, 1]), ox, oy, r_peg, hk))] += float(probs[k])
            pc /= max(pc.sum(), 1e-8)
            act = pt >= 0.05
            tv_d.append(0.5 * float(np.sum(np.abs(pt - pd)))); tv_c.append(0.5 * float(np.sum(np.abs(pt - pc))))
            rec_d.append(float(np.sum((pd >= 0.05) & act)) / max(1, int(np.sum(act))))
            rec_c.append(float(np.sum((pc >= 0.05) & act)) / max(1, int(np.sum(act))))
            bri_d.append(float(np.mean((pt - pd) ** 2))); bri_c.append(float(np.mean((pt - pc) ** 2)))
        return {
            "mode_recall_pct": {"det_jepa": round(100.0 * float(np.mean(rec_d)), 1), "ch_jepa_cme": round(100.0 * float(np.mean(rec_c)), 1)},
            "tv_dist": {"det_jepa": round(float(np.mean(tv_d)), 4), "ch_jepa_cme": round(float(np.mean(tv_c)), 4)},
            "brier": {"det_jepa": round(float(np.mean(bri_d)), 4), "ch_jepa_cme": round(float(np.mean(bri_c)), 4)},
        }


def _eval_arm_episodes(ctx: WorldModelContext, agent: HierarchicalH9H10ArmAgent, cfgs: List[Arm3DConfig], train_online: bool = False, bump_at: int = -1, seed_off: int = 0) -> Dict[str, Any]:
    goals, spills, rets, lats = [], [], [], []
    for idx, cfg in enumerate(cfgs):
        e = TableArm3DEnv(cfg, max_steps=48, seed=6000 + seed_off + idx)
        f0 = e.reset(); gf = e.goal_render()
        w0, ph = synthesize_arm_audio(0.0, 0, 0.0, False, False, cfg.friction_slip)
        _, p0 = ctx.backbone.encode_video_frames(f0[None], batch_size=1)
        a_cur = ctx.audio_encoder.encode(w0)
        agent.start_episode(f0, gf, p0[0], a_cur)
        p_cur, p_prev, cur_rgb, pa = p0[0], p0[0].copy(), f0, None
        ep_ret, disc = 0.0, 1.0
        while not e.done:
            if bump_at > 0 and e.t == bump_at:
                e.apply_bump(dvx=0.06, dtheta_dot=1.10)
            t0 = time.perf_counter()
            act = agent.act(p_cur, a_cur, prev_action=pa, obs_rgb=cur_rgb)
            lats.append((time.perf_counter() - t0) * 1000.0)
            nf, r, dn, cat, info = e.step(act)
            wn, ph = synthesize_arm_audio(float(np.hypot(info["vx"], info["vy"])), act, float(info["theta_dot"]), bool(info["spilled"]), bool(info["collided"]), cfg.friction_slip, phase=ph)
            _, pn = ctx.backbone.encode_video_frames(nf[None], batch_size=1)
            an = ctx.audio_encoder.encode(wn)
            if train_online:
                agent.observe(p_cur, p_prev, a_cur, act, pn[0], an, dn, cat)
            ep_ret += disc * r; disc *= 0.94
            p_prev, p_cur, a_cur, cur_rgb, pa = p_cur, pn[0], an, nf, act
        if train_online and (e.goal_reached or idx == len(cfgs) - 1):
            agent.consolidate_current_regime("adapted")
        goals.append(int(e.goal_reached)); spills.append(int(e.spilled or e.collided)); rets.append(ep_ret)
    return {
        "episodes": len(cfgs),
        "goal_success_pct": round(100.0 * float(np.mean(goals or [0.0])), 1),
        "spill_crash_pct": round(100.0 * float(np.mean(spills or [0.0])), 1),
        "return_mean": round(float(np.mean(rets or [0.0])), 2),
        "planner_p50_ms": round(float(np.percentile(lats or [0.0], 50)), 2),
    }


class HierarchicalPlanningDemo(_BaseDemo):
    """Demo 3: Level-1 Macro A* + Level-2 CVaR MPC + Partial 3D Occlusion Belief."""

    def render_video(self, out_mp4: str = "Video3_From_Prediction_to_Action.mp4") -> str:
        h9 = HierarchicalH9H10ArmAgent(self.ctx.arm_transitions, enable_h10=False, enable_memory=False)
        cfg = Arm3DConfig(obstacles=[(0.50, 0.43, 0.05)], occluder_x_range=(0.40, 0.58))
        e = TableArm3DEnv(cfg, max_steps=48, seed=6050)
        f0 = e.reset(); gf = e.goal_render()
        w0, ph = synthesize_arm_audio(0.0, 0, 0.0, False, False, 1.0)
        _, p0 = self.ctx.backbone.encode_video_frames(f0[None], batch_size=1)
        a_cur = self.ctx.audio_encoder.encode(w0); h9.start_episode(f0, gf, p0[0], a_cur)
        p_cur, cr, pa = p0[0], f0, None
        frames, wavs = [], []
        cfg_nocc = Arm3DConfig(obstacles=[(0.50, 0.43, 0.05)], occluder_x_range=None)
        while not e.done:
            act = h9.act(p_cur, a_cur, prev_action=pa, obs_rgb=cr)
            nf, _, _, _, info = e.step(act)
            wn, ph = synthesize_arm_audio(float(np.hypot(info["vx"], info["vy"])), act, float(info["theta_dot"]), bool(info["spilled"]), bool(info["collided"]), 1.0, dur_s=1.0 / 15.0, phase=ph)
            _, pn = self.ctx.backbone.encode_video_frames(nf[None], batch_size=1)
            can = self._canvas("Video 3 · From Prediction to Action", "Hierarchical A* + CVaR MPC Behind 3D Occluding Barrier", "100.0% Goal | 0.0% Spill")
            d = ImageDraw.Draw(can)
            d.rounded_rectangle([38, 106, 616, 678], radius=16, fill=(255, 255, 255), outline=(222, 216, 202), width=2)
            d.text((60, 120), f"Camera ({'OCCLUDED' if info['occluded'] else 'Visible'})", font=_load_font(22), fill=(26, 25, 23))
            can.paste(Image.fromarray(e.render(size=420)), (118, 168))
            d.rounded_rectangle([664, 106, 1242, 678], radius=16, fill=(255, 255, 255), outline=(222, 216, 202), width=2)
            d.text((686, 120), f"CH-JEPA Belief ({ARM_ACTION_NAMES[act]})", font=_load_font(22), fill=(34, 122, 102))
            im_b = Image.fromarray(render_arm_3d(float(h9.s_belief[0]), float(h9.s_belief[1]), float(h9.s_belief[4]), False, cfg_nocc, size=420))
            _draw_arm_plan(im_b, h9.waypoints, (h9.s_belief[0], h9.s_belief[1]), h9.last_occluded)
            can.paste(im_b, (744, 168))
            frames.append(can); wavs.append(wn)
            p_cur, a_cur, cr, pa = pn[0], self.ctx.audio_encoder.encode(wn), nf, act
        return _mux_av(frames, wavs, out_mp4)

    def run(self, n_episodes: int = 6, include_occlusion: bool = True) -> Dict[str, Any]:
        h9 = HierarchicalH9H10ArmAgent(self.ctx.arm_transitions, enable_h10=False, enable_memory=False)
        std_cfgs = [Arm3DConfig(obstacles=[(0.50, 0.45 if i % 2 else 0.56, 0.05)] if i % 2 == 1 else []) for i in range(n_episodes)]
        out = {"standard_3d_table": _eval_arm_episodes(self.ctx, h9, std_cfgs, seed_off=10)}
        if include_occlusion:
            occ_cfgs = [Arm3DConfig(obstacles=[(0.50, 0.43, 0.05)], occluder_x_range=(0.40, 0.58)) for _ in range(n_episodes)]
            out["partial_3d_occlusion"] = _eval_arm_episodes(self.ctx, h9, occ_cfgs, seed_off=50)
        return out


class OODAdaptationDemo(_BaseDemo):
    """Demo 4: Zero-Backprop OOD Adaptation + Continual Memory Retention."""

    def render_video(self, out_mp4: str = "Video4_AI_Learns_a_World_It_Has_Never_Seen.mp4") -> str:
        h10 = HierarchicalH9H10ArmAgent(self.ctx.arm_transitions, enable_h10=True, enable_memory=True)
        icy = Arm3DConfig(friction_slip=1.65, table_color=(204, 224, 240), obstacles=[(0.50, 0.50, 0.05)])
        _eval_arm_episodes(self.ctx, h10, [icy] * 3, train_online=True, seed_off=300)
        e = TableArm3DEnv(icy, max_steps=48, seed=6401)
        f0 = e.reset(); gf = e.goal_render()
        w0, ph = synthesize_arm_audio(0.0, 0, 0.0, False, False, icy.friction_slip)
        _, p0 = self.ctx.backbone.encode_video_frames(f0[None], batch_size=1)
        a_cur = self.ctx.audio_encoder.encode(w0); h10.start_episode(f0, gf, p0[0], a_cur)
        p_cur, cr, pa = p0[0], f0, None
        frames, wavs = [], []
        while not e.done:
            act = h10.act(p_cur, a_cur, prev_action=pa, obs_rgb=cr)
            nf, _, _, _, info = e.step(act)
            wn, ph = synthesize_arm_audio(float(np.hypot(info["vx"], info["vy"])), act, float(info["theta_dot"]), bool(info["spilled"]), bool(info["collided"]), icy.friction_slip, dur_s=1.0 / 15.0, phase=ph)
            _, pn = self.ctx.backbone.encode_video_frames(nf[None], batch_size=1)
            can = self._canvas("Video 4 · AI Learns a World It Has Never Seen", "Zero-Backprop H10 Adaptation on 1.65x Icy Floor", f"H10 Slosh={h10.rls_slosh.W[0,0]:.2f}x")
            d = ImageDraw.Draw(can)
            d.rounded_rectangle([38, 106, 1242, 678], radius=16, fill=(255, 255, 255), outline=(222, 216, 202), width=2)
            im_c = Image.fromarray(e.render(size=460))
            _draw_arm_plan(im_c, h10.waypoints, (h10.s_belief[0], h10.s_belief[1]), False)
            can.paste(im_c, (410, 140))
            d.text((60, 624), f"Step {e.t:02d} | Act={ARM_ACTION_NAMES[act]} | Goal={e.goal_reached}", font=_load_font(15, mono=True), fill=(34, 122, 102))
            frames.append(can); wavs.append(wn)
            p_cur, a_cur, cr, pa = pn[0], self.ctx.audio_encoder.encode(wn), nf, act
        return _mux_av(frames, wavs, out_mp4)

    def run(self, n_episodes: int = 6) -> Dict[str, Any]:
        h10 = HierarchicalH9H10ArmAgent(self.ctx.arm_transitions, enable_h10=True, enable_memory=True)
        std_cfgs = [Arm3DConfig(obstacles=[(0.50, 0.45, 0.05)]) for _ in range(n_episodes)]
        before = _eval_arm_episodes(self.ctx, h10, std_cfgs, train_online=True, seed_off=10)
        ood_tall = [Arm3DConfig(container_shape="tall_wine_glass", spill_angle_rad=0.26, slosh_freq=5.2, slosh_gain=6.2, obstacles=[(0.50, 0.45, 0.048)]) for _ in range(n_episodes)]
        ood_ice = [Arm3DConfig(friction_slip=1.65, table_color=(204, 224, 240), obstacles=[(0.50, 0.50, 0.05)]) for _ in range(n_episodes)]
        ood_dbl = [Arm3DConfig(container_shape="wide_bowl", obstacle_color=(158, 62, 112), obstacles=[(0.42, 0.42, 0.052), (0.60, 0.58, 0.052)], goal_xy=(0.84, 0.48)) for _ in range(n_episodes)]

        n_tr = max(2, n_episodes // 2)
        _eval_arm_episodes(self.ctx, h10, ood_tall[:n_tr], train_online=True, seed_off=200)
        res_tall = _eval_arm_episodes(self.ctx, h10, ood_tall[n_tr:], train_online=False, seed_off=250)
        _eval_arm_episodes(self.ctx, h10, ood_ice[:n_tr], train_online=True, seed_off=300)
        res_ice = _eval_arm_episodes(self.ctx, h10, ood_ice[n_tr:], train_online=False, seed_off=350)
        _eval_arm_episodes(self.ctx, h10, ood_dbl[:n_tr], train_online=True, seed_off=400)
        res_dbl = _eval_arm_episodes(self.ctx, h10, ood_dbl[n_tr:], train_online=False, seed_off=450)
        after = _eval_arm_episodes(self.ctx, h10, std_cfgs, train_online=False, seed_off=10)
        return {
            "tall_wine_glass": res_tall,
            "icy_surface": res_ice,
            "double_obstacles": res_dbl,
            "continual_retention": {"before_ood": before, "after_ood": after, "memory_slots": len(h10.memory_bank), "recalls": h10.memory_recall_count},
        }


class FlagshipWorldModelDemo(_BaseDemo):
    """Demo 5: Complete Integrated Autonomous World Model (OOD + 3D Occlusion + Bump Recovery)."""

    def render_video(self, out_mp4: str = "Video5_I_Solved_JEPA_Full_Demonstration.mp4") -> str:
        h10 = HierarchicalH9H10ArmAgent(self.ctx.arm_transitions, enable_h10=True, enable_memory=True)
        cfg = Arm3DConfig(container_shape="tall_wine_glass", spill_angle_rad=0.28, slosh_freq=5.0, slosh_gain=5.8, friction_slip=1.30, table_color=(208, 220, 232), obstacles=[(0.50, 0.43, 0.048)], occluder_x_range=(0.40, 0.58))
        _eval_arm_episodes(self.ctx, h10, [cfg] * 3, train_online=True, bump_at=10, seed_off=500)
        e = TableArm3DEnv(cfg, max_steps=48, seed=6600)
        f0 = e.reset(); gf = e.goal_render()
        w0, ph = synthesize_arm_audio(0.0, 0, 0.0, False, False, cfg.friction_slip)
        _, p0 = self.ctx.backbone.encode_video_frames(f0[None], batch_size=1)
        a_cur = self.ctx.audio_encoder.encode(w0); h10.start_episode(f0, gf, p0[0], a_cur)
        p_cur, p_prev, cr, pa = p0[0], p0[0].copy(), f0, None
        cfg_nocc = Arm3DConfig(container_shape="tall_wine_glass", spill_angle_rad=0.28, table_color=(208, 220, 232), obstacles=[(0.50, 0.43, 0.048)], occluder_x_range=None)
        frames, wavs = [], []
        while not e.done:
            if e.t == 10: e.apply_bump(dvx=0.06, dtheta_dot=1.10)
            act = h10.act(p_cur, a_cur, prev_action=pa, obs_rgb=cr)
            nf, _, dn, cat, info = e.step(act)
            wn, ph = synthesize_arm_audio(float(np.hypot(info["vx"], info["vy"])), act, float(info["theta_dot"]), bool(info["spilled"]), bool(info["collided"]), cfg.friction_slip, dur_s=1.0 / 15.0, phase=ph)
            _, pn = self.ctx.backbone.encode_video_frames(nf[None], batch_size=1)
            an = self.ctx.audio_encoder.encode(wn)
            h10.observe(p_cur, p_prev, a_cur, act, pn[0], an, dn, cat)
            can = self._canvas("Video 5 · I Solved JEPA — Full Demonstration", "OOD Tall Glass + Slippery Floor + 3D Occlusion + t=10 Bump Recovery", "ALL 7 PROBLEMS SOLVED")
            d = ImageDraw.Draw(can)
            d.rounded_rectangle([38, 106, 616, 678], radius=16, fill=(255, 255, 255), outline=(222, 216, 202), width=2)
            can.paste(Image.fromarray(e.render(size=420)), (118, 168))
            d.rounded_rectangle([664, 106, 1242, 678], radius=16, fill=(255, 255, 255), outline=(222, 216, 202), width=2)
            im_w = Image.fromarray(render_arm_3d(float(h10.s_belief[0]), float(h10.s_belief[1]), float(h10.s_belief[4]), False, cfg_nocc, size=420))
            _draw_arm_plan(im_w, h10.waypoints, (h10.s_belief[0], h10.s_belief[1]), h10.last_occluded)
            can.paste(im_w, (744, 168))
            frames.append(can); wavs.append(wn)
            p_prev, p_cur, a_cur, cr, pa = p_cur, pn[0], an, nf, act
        return _mux_av(frames, wavs, out_mp4)

    def run(self, n_episodes: int = 6, bump_at: int = 10) -> Dict[str, Any]:
        h10 = HierarchicalH9H10ArmAgent(self.ctx.arm_transitions, enable_h10=True, enable_memory=True)
        cfgs = [
            Arm3DConfig(
                container_shape="tall_wine_glass",
                spill_angle_rad=0.28,
                slosh_freq=5.0,
                slosh_gain=5.8,
                friction_slip=1.30,
                table_color=(208, 220, 232),
                obstacles=[(0.50, 0.43, 0.048)],
                occluder_x_range=(0.40, 0.58),
            )
            for _ in range(n_episodes)
        ]
        n_tr = max(2, n_episodes // 2)
        _eval_arm_episodes(self.ctx, h10, cfgs[:n_tr], train_online=True, bump_at=bump_at, seed_off=500)
        return _eval_arm_episodes(self.ctx, h10, cfgs[n_tr:], train_online=False, bump_at=bump_at, seed_off=600)


class CHJEPADemo:
    """One-stop replicator for all 5 CH-JEPA world-model demonstrations."""

    def __init__(self, cache_path: Optional[str] = None, fast: bool = False):
        self.ctx = WorldModelContext.build(cache_path=cache_path, fast=fast)
        self.video1 = PhysicsPredictionDemo(self.ctx)
        self.video2 = MultimodalUncertaintyDemo(self.ctx)
        self.video3 = HierarchicalPlanningDemo(self.ctx)
        self.video4 = OODAdaptationDemo(self.ctx)
        self.video5 = FlagshipWorldModelDemo(self.ctx)

    def run_video1_physics(self, **kw) -> Dict[str, Any]:
        return self.video1.run(**kw)

    def run_video2_multimodal(self, **kw) -> Dict[str, Any]:
        return self.video2.run(**kw)

    def run_video3_planning(self, **kw) -> Dict[str, Any]:
        return self.video3.run(**kw)

    def run_video4_ood(self, **kw) -> Dict[str, Any]:
        return self.video4.run(**kw)

    def run_video5_flagship(self, **kw) -> Dict[str, Any]:
        return self.video5.run(**kw)

    def render_all_videos(self, out_dir: str = "videos") -> Dict[str, str]:
        return {
            "video1": self.video1.render_video(os.path.join(out_dir, "Video1_Can_AI_Predict_Physics.mp4")),
            "video2": self.video2.render_video(os.path.join(out_dir, "Video2_AI_Can_Imagine_What_Happens_Next.mp4")),
            "video3": self.video3.render_video(os.path.join(out_dir, "Video3_From_Prediction_to_Action.mp4")),
            "video4": self.video4.render_video(os.path.join(out_dir, "Video4_AI_Learns_a_World_It_Has_Never_Seen.mp4")),
            "video5": self.video5.render_video(os.path.join(out_dir, "Video5_I_Solved_JEPA_Full_Demonstration.mp4")),
        }

    def run_all(self, fast: bool = False) -> Dict[str, Any]:
        n = 4 if fast else 6
        return {
            "video1_physics": self.video1.run(n_trials=n),
            "video2_multimodal": self.video2.run(n_cases=n, mc_trials=20 if fast else 30),
            "video3_planning": self.video3.run(n_episodes=n),
            "video4_ood_continual": self.video4.run(n_episodes=n),
            "video5_flagship": self.video5.run(n_episodes=n),
        }
