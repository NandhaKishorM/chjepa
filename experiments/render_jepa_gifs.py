"""Render crisp animated physics rollout GIFs from live JEPA trajectories (Exp 2 & Exp 3/4)."""

from __future__ import annotations

import os
import sys

import numpy as np
import torch
from PIL import Image, ImageDraw

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from jepa_world.models import (
    AuxiliaryOutcomeHeads,
    ConvJEPAEncoder,
    DeterministicPredictor,
    MultimodalPredictor,
)
from jepa_world.physics_env import (
    ARM_ACTION_NAMES,
    TableArmConfig,
    TableGlassArmEnv,
    render_glass_arm_frame,
)
from jepa_world.planner import CMEJEPALongHorizonPlanner, DetJEPACEMPlanner


def _draw_side_by_side_frame(
    f_left: np.ndarray,
    f_right: np.ndarray,
    title: str,
    left_label: str,
    right_label: str,
    left_status: str,
    right_status: str,
    left_ok: bool,
    right_ok: bool,
) -> Image.Image:
    W, H = 680, 360
    canvas = Image.new("RGB", (W, H), (250, 249, 245))
    d = ImageDraw.Draw(canvas)
    d.text((20, 14), title, fill=(26, 25, 23))

    for x0, arr, lbl, st, ok in [
        (20, f_left, left_label, left_status, left_ok),
        (360, f_right, right_label, right_status, right_ok),
    ]:
        im = Image.fromarray(arr).resize((280, 280), Image.Resampling.NEAREST)
        canvas.paste(im, (x0, 44))
        border_col = (45, 106, 79) if ok else (179, 38, 30)
        d.rectangle([x0 - 2, 42, x0 + 281, 325], outline=border_col, width=3)
        d.text((x0, 332), f"{lbl}: {st}", fill=border_col)
    return canvas


def generate_arm_comparison_gif(artifacts_dir: str = os.path.join(ROOT, "artifacts")) -> str:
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

    det_ag = DetJEPACEMPlanner(det_enc, det_pred, det_haz, dev, horizon=10, n_samples=64, n_iters=3, haz_weight=3.5, seed=0)
    cme_ag = CMEJEPALongHorizonPlanner(cme_enc, cme_pred, cme_haz, dev, transitions, enable_h10=True, seed=0)

    # Adapt H10 on 5 tall-wine-glass probe episodes first (zero backprop!)
    ood_cfg = TableArmConfig(container_shape="tall_wine_glass", spill_angle_rad=0.26, slosh_freq=5.2, slosh_gain=6.2, obstacles=[(0.52, 0.56, 0.048)])
    for ep in range(5):
        pe = TableGlassArmEnv(ood_cfg, max_steps=36, seed=700 + ep)
        o = pe.reset()
        cme_ag.set_goal_obs(pe.goal_obs())
        while not pe.done:
            a = cme_ag.act(o)
            no, _, dn, cat, _ = pe.step(a)
            cme_ag.observe(o, a, no, dn, cat)
            o = no

    e_det = TableGlassArmEnv(ood_cfg, max_steps=36, seed=99)
    e_cme = TableGlassArmEnv(ood_cfg, max_steps=36, seed=99)
    od = e_det.reset(start_xy=(0.18, 0.52))
    oc = e_cme.reset(start_xy=(0.18, 0.52))
    det_ag.set_goal_obs(e_det.goal_obs())
    cme_ag.set_goal_obs(e_cme.goal_obs())

    frames = []
    for t in range(36):
        fd = render_glass_arm_frame(e_det.gx, e_det.gy, e_det.theta, e_det.spilled, ood_cfg, size=192)
        fc = render_glass_arm_frame(e_cme.gx, e_cme.gy, e_cme.theta, e_cme.spilled, ood_cfg, size=192)
        ld = "SPILLED" if e_det.spilled else ("GOAL!" if e_det.goal_reached else f"t={t} th={e_det.theta:+.2f}")
        lc = "SPILLED" if e_cme.spilled else ("GOAL!" if e_cme.goal_reached else f"t={t} th={e_cme.theta:+.2f}")
        frames.append(_draw_side_by_side_frame(fd, fc, "OOD Unfamiliar Tall Wine Glass Transport (No Neural Retraining)", "DetJEPA+CEM", "CME-JEPA+H10 (Ours)", ld, lc, not e_det.spilled, not e_cme.spilled))
        if e_det.done and e_cme.done:
            break
        if not e_det.done:
            ad = det_ag.act(od)
            od, _, _, _, _ = e_det.step(ad)
        if not e_cme.done:
            ac = cme_ag.act(oc)
            oc, _, _, _, _ = e_cme.step(ac)

    for _ in range(6):
        frames.append(frames[-1])
    out_gif = os.path.join(artifacts_dir, "exp4_tall_glass_comparison.gif")
    frames[0].save(out_gif, save_all=True, append_images=frames[1:], duration=130, loop=0)
    return out_gif


if __name__ == "__main__":
    p = generate_arm_comparison_gif()
    print("Generated GIF:", p)
