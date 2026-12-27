"""3D Perspective Pinhole-Camera Tabletop Physics Simulator & Renderer (224x224 & 480x480 HD).

Simulates real-world Newtonian ramp/collision dynamics, multimodal corner-contact uncertainty,
2-link 3D robotic arm + coupled fluid-slosh water glass transport, OOD physical worlds
(tall narrow wine glass, icy surface, rearranged obstacles, unseen ramp angles), and
partial 3D foreground occlusion (`3D` opaque/slotted barrier hiding objects mid-trajectory).

Outputs ONLY rendered RGB camera frames for the AI — internal ground-truth 3D state
is strictly reserved for physics integration, linear-probe verification, and video overlays.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageDraw

ARM_ACTIONS: List[Tuple[float, float]] = [
    (0.0, 0.0),     # 0: coast / damp
    (0.62, 0.0),    # 1: gentle push right
    (1.20, 0.0),    # 2: medium push right
    (2.35, 0.0),    # 3: aggressive jerk right (myopic fast reward, delayed spill!)
    (-0.58, 0.0),   # 4: gentle brake / anti-slosh counter-accel
    (-1.35, 0.0),   # 5: strong brake
    (0.55, 0.90),   # 6: steer far/back + right
    (0.55, -0.90),  # 7: steer near/front + right
]
ARM_ACTION_NAMES = [
    "coast",
    "gentle_right",
    "medium_right",
    "aggressive_jerk_right",
    "gentle_brake",
    "strong_brake",
    "steer_back_right",
    "steer_front_right",
]


def _project_3d(wx: float, wy: float, wz: float, W: int, H: int) -> Tuple[int, int, float]:
    """Project 3D tabletop coords (`wy=0` far back, `wy=1` near front, `wz>=0` up) -> `(px, py, scale)`."""
    depth = 1.75 - 0.65 * wy
    scale = 1.25 / depth
    cx = W * 0.5 + (wx - 0.5) * (W * 0.82) * scale
    cy = H * 0.28 + wy * (H * 0.50) * scale - wz * (H * 0.60) * scale
    return int(round(cx)), int(round(cy)), scale


@dataclass
class Ramp3DConfig:
    ramp_angle_deg: float = 22.0
    ramp_end_x: float = 0.40
    friction: float = 0.08
    ball_radius: float = 0.042
    ball_color: Tuple[int, int, int] = (224, 96, 52)
    table_color: Tuple[int, int, int] = (214, 196, 170)
    obstacle_pos: Optional[Tuple[float, float]] = None
    obstacle_size: Tuple[float, float] = (0.045, 0.060)
    obstacle_color: Tuple[int, int, int] = (54, 82, 114)
    obstacle_shape: str = "box"  # "box" | "peg" (cylindrical splitter for multimodal branching!)
    restitution: float = 0.74
    contact_jitter: float = 0.0
    occluder_x_range: Optional[Tuple[float, float]] = None  # Partial 3D foreground occluding wall!
    spurious_lamp: Optional[str] = None  # "red" | "green" | None (causal confounder test!)
    surface_material: str = "wood"       # "wood" | "ice" | "rubber" (acoustic signature!)


def render_ramp_3d(
    bx: float,
    by: float,
    cfg: Ramp3DConfig,
    size: int = 224,
    goal_x: float = 0.88,
) -> np.ndarray:
    """Render 3D perspective Ball + Ramp + Obstacle (+ optional 3D Occluder) scene into `(size, size, 3)`."""
    W = H = size
    img = Image.new("RGB", (W, H), (235, 240, 245))
    draw = ImageDraw.Draw(img)

    # Background lab room horizon
    draw.rectangle([0, 0, W, int(H * 0.28)], fill=(224, 230, 238))
    draw.line([(0, int(H * 0.28)), (W, int(H * 0.28))], fill=(185, 192, 204), width=2)
    if cfg.spurious_lamp in ("red", "green"):
        lc = (225, 48, 48) if cfg.spurious_lamp == "red" else (42, 195, 92)
        lr = max(7, size // 16)
        draw.rectangle([int(W * 0.10), int(H * 0.04), int(W * 0.26), int(H * 0.16)], fill=(45, 50, 58), outline=(25, 28, 34))
        draw.ellipse([int(W * 0.18) - lr, int(H * 0.10) - lr, int(W * 0.18) + lr, int(H * 0.10) + lr], fill=lc)

    # 3D Tabletop quad
    p00 = _project_3d(0.02, 0.02, 0.0, W, H)[:2]
    p10 = _project_3d(0.98, 0.02, 0.0, W, H)[:2]
    p11 = _project_3d(0.98, 0.98, 0.0, W, H)[:2]
    p01 = _project_3d(0.02, 0.98, 0.0, W, H)[:2]
    draw.polygon([p00, p10, p11, p01], fill=cfg.table_color, outline=(145, 130, 110))
    # Table front thickness slab
    p01_b = (p01[0], min(H - 1, p01[1] + max(6, size // 28)))
    p11_b = (p11[0], min(H - 1, p11[1] + max(6, size // 28)))
    draw.polygon([p01, p11, p11_b, p01_b], fill=(158, 140, 118))

    # Perspective floor grid
    for k in (0.2, 0.4, 0.6, 0.8):
        a = _project_3d(k, 0.04, 0.0, W, H)[:2]
        b = _project_3d(k, 0.96, 0.0, W, H)[:2]
        draw.line([a, b], fill=(196, 180, 158), width=1)
        c = _project_3d(0.04, k, 0.0, W, H)[:2]
        d = _project_3d(0.96, k, 0.0, W, H)[:2]
        draw.line([c, d], fill=(196, 180, 158), width=1)

    # Goal line on right
    ga = _project_3d(goal_x, 0.06, 0.002, W, H)[:2]
    gb = _project_3d(goal_x, 0.94, 0.002, W, H)[:2]
    draw.line([ga, gb], fill=(45, 145, 88), width=max(2, size // 64))

    # 3D Wedge Ramp on left (`x <= ramp_end_x`)
    top_h = (cfg.ramp_end_x - 0.05) * math.tan(math.radians(cfg.ramp_angle_deg)) * 0.65
    r_tl = _project_3d(0.05, 0.10, top_h, W, H)[:2]
    r_tr = _project_3d(cfg.ramp_end_x, 0.10, 0.0, W, H)[:2]
    r_br = _project_3d(cfg.ramp_end_x, 0.90, 0.0, W, H)[:2]
    r_bl = _project_3d(0.05, 0.90, top_h, W, H)[:2]
    r_bl0 = _project_3d(0.05, 0.90, 0.0, W, H)[:2]
    draw.polygon([r_tl, r_tr, r_br, r_bl], fill=(182, 156, 126), outline=(120, 98, 74))
    draw.polygon([r_bl, r_br, r_bl0], fill=(138, 114, 88), outline=(98, 80, 60))

    def _draw_obstacle():
        if cfg.obstacle_pos is None:
            return
        ox, oy = cfg.obstacle_pos
        hw, hh = cfg.obstacle_size
        oh = 0.14
        col = cfg.obstacle_color
        dark = tuple(max(0, c - 28) for c in col)
        light = tuple(min(255, c + 24) for c in col)
        if cfg.obstacle_shape == "peg":
            bx0, by0, sc0 = _project_3d(ox, oy, 0.0, W, H)
            tx0, ty0, _ = _project_3d(ox, oy, oh, W, H)
            rr = max(4, int(hw * W * 0.85 * sc0))
            draw.rectangle([tx0 - rr, ty0, bx0 + rr, by0], fill=dark, outline=(28, 36, 48))
            draw.ellipse([bx0 - rr, by0 - int(rr * 0.55), bx0 + rr, by0 + int(rr * 0.55)], fill=dark)
            draw.ellipse([tx0 - rr, ty0 - int(rr * 0.55), tx0 + rr, ty0 + int(rr * 0.55)], fill=light, outline=(28, 36, 48))
            return
        # Base & top corners
        b_fl = _project_3d(ox - hw, oy + hh, 0.0, W, H)[:2]
        b_fr = _project_3d(ox + hw, oy + hh, 0.0, W, H)[:2]
        t_bl = _project_3d(ox - hw, oy - hh, oh, W, H)[:2]
        t_br = _project_3d(ox + hw, oy - hh, oh, W, H)[:2]
        t_fr = _project_3d(ox + hw, oy + hh, oh, W, H)[:2]
        t_fl = _project_3d(ox - hw, oy + hh, oh, W, H)[:2]
        draw.polygon([b_fl, b_fr, t_fr, t_fl], fill=col, outline=(28, 36, 48))
        draw.polygon([t_bl, t_br, t_fr, t_fl], fill=light, outline=(28, 36, 48))
        draw.polygon([b_fr, _project_3d(ox + hw, oy - hh, 0.0, W, H)[:2], t_br, t_fr], fill=dark, outline=(28, 36, 48))

    def _draw_ball():
        bz = max(0.0, (cfg.ramp_end_x - bx) * math.tan(math.radians(cfg.ramp_angle_deg)) * 0.65) if bx < cfg.ramp_end_x else 0.0
        sx, sy, _ = _project_3d(bx, by, bz, W, H)
        cx, cy, sc = _project_3d(bx, by, bz + cfg.ball_radius * 0.9, W, H)
        rad = max(4, int(cfg.ball_radius * W * 0.85 * sc))
        # Cast shadow
        draw.ellipse([sx - rad, sy - int(rad * 0.45), sx + rad, sy + int(rad * 0.45)], fill=(118, 106, 92))
        # Shaded 3D sphere
        dark_b = tuple(max(0, c - 45) for c in cfg.ball_color)
        draw.ellipse([cx - rad, cy - rad, cx + rad, cy + rad], fill=cfg.ball_color, outline=dark_b)
        hr = max(2, rad // 3)
        draw.ellipse([cx - rad // 2, cy - rad // 2, cx - rad // 2 + hr, cy - rad // 2 + hr], fill=(255, 225, 205))

    # Depth-sort ball vs obstacle by `wy`
    if cfg.obstacle_pos is not None and by < cfg.obstacle_pos[1]:
        _draw_ball()
        _draw_obstacle()
    else:
        _draw_obstacle()
        _draw_ball()

    # Optional 3D foreground occluding screen (for Partial 3D Occlusion experiments!)
    if cfg.occluder_x_range is not None:
        ox0, ox1 = cfg.occluder_x_range
        oc_h = 0.42
        oy_front = 0.86
        p_bl = _project_3d(ox0, oy_front, 0.0, W, H)[:2]
        p_br = _project_3d(ox1, oy_front, 0.0, W, H)[:2]
        p_tr = _project_3d(ox1, oy_front, oc_h, W, H)[:2]
        p_tl = _project_3d(ox0, oy_front, oc_h, W, H)[:2]
        p_tl_b = _project_3d(ox0, oy_front - 0.06, oc_h, W, H)[:2]
        p_tr_b = _project_3d(ox1, oy_front - 0.06, oc_h, W, H)[:2]
        draw.polygon([p_bl, p_br, p_tr, p_tl], fill=(124, 96, 68), outline=(58, 42, 28))
        draw.polygon([p_tl_b, p_tr_b, p_tr, p_tl], fill=(154, 122, 90), outline=(58, 42, 28))

    return np.asarray(img, dtype=np.uint8)


class BallRamp3DEnv:
    def __init__(self, cfg: Optional[Ramp3DConfig] = None, seed: int = 0):
        self.cfg = cfg or Ramp3DConfig()
        self.rng = np.random.default_rng(seed)
        self.bx = 0.14; self.by = 0.50; self.vx = 0.0; self.vy = 0.0
        self.t = 0; self.hit_obstacle = False
        self.reset()

    def reset(self, bx: Optional[float] = None, by: Optional[float] = None, cfg: Optional[Ramp3DConfig] = None) -> np.ndarray:
        if cfg is not None:
            self.cfg = cfg
        self.bx = float(bx if bx is not None else self.rng.uniform(0.10, 0.20))
        self.by = float(by if by is not None else self.rng.uniform(0.32, 0.68))
        self.vx = 0.0
        self.vy = 0.0
        self.t = 0
        self.hit_obstacle = False
        return self.render()

    def render(self, size: int = 224) -> np.ndarray:
        return render_ramp_3d(self.bx, self.by, self.cfg, size=size)

    def state_vector(self) -> np.ndarray:
        return np.array([self.bx, self.by, self.vx, self.vy], dtype=np.float32)

    def step(self, dt: float = 0.06) -> Tuple[np.ndarray, Dict[str, Any]]:
        sub = 10
        h = dt / sub
        g = 1.65
        alpha = math.radians(self.cfg.ramp_angle_deg)
        r = self.cfg.ball_radius
        for _ in range(sub):
            ax = (5.0 / 7.0) * g * math.sin(alpha) * math.cos(alpha) if self.bx < self.cfg.ramp_end_x else 0.0
            ay = 0.0
            f_n = g * math.cos(alpha) if self.bx < self.cfg.ramp_end_x else g
            sp = math.hypot(self.vx, self.vy)
            if sp > 1e-4:
                drag = self.cfg.friction * f_n
                ax -= drag * (self.vx / sp)
                ay -= drag * (self.vy / sp)
            self.vx += ax * h
            self.vy += ay * h
            if sp < 0.012 and self.bx >= self.cfg.ramp_end_x:
                self.vx *= 0.85; self.vy *= 0.85
            self.bx += self.vx * h
            self.by += self.vy * h

            if self.by < 0.08: self.by = 0.08; self.vy = abs(self.vy) * 0.65
            elif self.by > 0.92: self.by = 0.92; self.vy = -abs(self.vy) * 0.65
            if self.bx < 0.06: self.bx = 0.06; self.vx = abs(self.vx) * 0.65
            elif self.bx > 0.93: self.bx = 0.93; self.vx = -abs(self.vx) * 0.45

            if self.cfg.obstacle_pos is not None:
                ox, oy = self.cfg.obstacle_pos
                hw, hh = self.cfg.obstacle_size
                if self.cfg.obstacle_shape == "peg":
                    dx, dy = self.bx - ox, self.by - oy
                    dist = math.hypot(dx, dy)
                    if dist < r + hw:
                        self.hit_obstacle = True
                        ang = math.atan2(dy, dx)
                        if self.cfg.contact_jitter > 0.0:
                            ang += float(self.rng.normal(0.0, self.cfg.contact_jitter))
                        nx, ny = math.cos(ang), math.sin(ang)
                        ov = (r + hw) - dist
                        self.bx += nx * (ov + 1e-3); self.by += ny * (ov + 1e-3)
                        vn = self.vx * nx + self.vy * ny
                        if vn < 0.0:
                            e = self.cfg.restitution
                            self.vx -= (1.0 + e) * vn * nx
                            self.vy -= (1.0 + e) * vn * ny
                            if abs(ny) > 0.24:
                                self.vy += math.copysign(0.28 * max(0.20, sp), ny)
                                self.vx = max(self.vx, 0.12 * sp)
                else:
                    cx = min(max(self.bx, ox - hw), ox + hw)
                    cy = min(max(self.by, oy - hh), oy + hh)
                    dx, dy = self.bx - cx, self.by - cy
                    dist = math.hypot(dx, dy)
                    if dist < r:
                        self.hit_obstacle = True
                        nx, ny = (-1.0, 0.0) if dist < 1e-5 else (dx / dist, dy / dist)
                        if self.cfg.contact_jitter > 0.0 and abs(self.by - oy) < 0.085:
                            jit = float(self.rng.normal(0.0, self.cfg.contact_jitter))
                            ny = max(-0.96, min(0.96, ny + 1.8 * (self.by - oy) / max(0.03, hh) + jit))
                            nm = math.hypot(nx, ny); nx /= nm; ny /= nm
                        ov = r - dist
                        self.bx += nx * (ov + 1e-3); self.by += ny * (ov + 1e-3)
                        vn = self.vx * nx + self.vy * ny
                        if vn < 0.0:
                            e = self.cfg.restitution
                            self.vx -= (1.0 + e) * vn * nx
                            self.vy -= (1.0 + e) * vn * ny
                            if abs(ny) > 0.14:
                                self.vy += math.copysign(0.36 * max(0.25, sp), ny)
                                self.vx = max(self.vx, 0.15 * sp)
        self.t += 1
        return self.render(), {"bx": self.bx, "by": self.by, "vx": self.vx, "vy": self.vy, "hit": self.hit_obstacle}

    def classify_outcome(self, ox: float, oy: float) -> str:
        if self.cfg.obstacle_shape == "peg":
            if not self.hit_obstacle and self.bx > ox + self.cfg.obstacle_size[0] + 0.05:
                return "D_pass_clean"
            if self.by > oy + 0.045:
                return "A_left"
            if self.by < oy - 0.045:
                return "B_right"
            return "C_stop"
        if self.bx > ox + self.cfg.obstacle_size[0] + 0.04:
            if not self.hit_obstacle:
                return "D_pass_clean"
            return "A_left" if self.by > oy else "B_right"
        if abs(self.by - oy) > self.cfg.obstacle_size[1] + 0.045:
            return "A_left" if self.by > oy else "B_right"
        return "C_stop"


@dataclass
class Arm3DConfig:
    container_shape: str = "standard_mug"   # "standard_mug" | "tall_wine_glass" | "wide_bowl"
    spill_angle_rad: float = 0.42
    slosh_freq: float = 4.2
    slosh_damping: float = 0.11
    slosh_gain: float = 5.2
    friction_slip: float = 1.0
    table_color: Tuple[int, int, int] = (212, 195, 170)
    obstacles: List[Tuple[float, float, float]] = field(default_factory=list)
    obstacle_color: Tuple[int, int, int] = (58, 72, 92)
    goal_xy: Tuple[float, float] = (0.82, 0.52)
    goal_radius: float = 0.088
    occluder_x_range: Optional[Tuple[float, float]] = None  # Foreground 3D occluding barrier!
    spurious_lamp: Optional[str] = None  # "red" | "green" | None (causal confounder test!)


def render_arm_3d(gx: float, gy: float, theta: float, spilled: bool, cfg: Arm3DConfig, size: int = 224) -> np.ndarray:
    W = H = size
    img = Image.new("RGB", (W, H), (235, 240, 246))
    draw = ImageDraw.Draw(img)
    draw.rectangle([0, 0, W, int(H * 0.26)], fill=(224, 230, 238))
    if cfg.spurious_lamp in ("red", "green"):
        lc = (225, 48, 48) if cfg.spurious_lamp == "red" else (42, 195, 92)
        lr = max(7, size // 16)
        draw.rectangle([int(W * 0.10), int(H * 0.04), int(W * 0.26), int(H * 0.16)], fill=(45, 50, 58), outline=(25, 28, 34))
        draw.ellipse([int(W * 0.18) - lr, int(H * 0.10) - lr, int(W * 0.18) + lr, int(H * 0.10) + lr], fill=lc)

    p00 = _project_3d(0.02, 0.02, 0.0, W, H)[:2]
    p10 = _project_3d(0.98, 0.02, 0.0, W, H)[:2]
    p11 = _project_3d(0.98, 0.98, 0.0, W, H)[:2]
    p01 = _project_3d(0.02, 0.98, 0.0, W, H)[:2]
    draw.polygon([p00, p10, p11, p01], fill=cfg.table_color, outline=(145, 130, 110))
    p01_b = (p01[0], min(H - 1, p01[1] + max(6, size // 28)))
    p11_b = (p11[0], min(H - 1, p11[1] + max(6, size // 28)))
    draw.polygon([p01, p11, p11_b, p01_b], fill=(158, 140, 118))

    for k in (0.2, 0.4, 0.6, 0.8):
        draw.line([_project_3d(k, 0.04, 0.0, W, H)[:2], _project_3d(k, 0.96, 0.0, W, H)[:2]], fill=(196, 180, 158), width=1)
        draw.line([_project_3d(0.04, k, 0.0, W, H)[:2], _project_3d(0.96, k, 0.0, W, H)[:2]], fill=(196, 180, 158), width=1)

    # Goal pad on tabletop
    tx, ty, tsc = _project_3d(cfg.goal_xy[0], cfg.goal_xy[1], 0.002, W, H)
    tr = max(6, int(cfg.goal_radius * W * 0.9 * tsc))
    draw.ellipse([tx - tr, ty - int(tr * 0.6), tx + tr, ty + int(tr * 0.6)], fill=(166, 218, 184), outline=(42, 118, 74), width=2)

    # 3D cylindrical/box obstacles
    def _draw_obs(ox, oy, orad):
        oh = 0.13
        bx0, by0, sc0 = _project_3d(ox, oy, 0.0, W, H)
        tx0, ty0, _ = _project_3d(ox, oy, oh, W, H)
        rr = max(4, int(orad * W * 0.85 * sc0))
        col = cfg.obstacle_color
        dark = tuple(max(0, c - 26) for c in col)
        light = tuple(min(255, c + 26) for c in col)
        draw.rectangle([tx0 - rr, ty0, bx0 + rr, by0], fill=dark, outline=(25, 32, 42))
        draw.ellipse([bx0 - rr, by0 - int(rr * 0.55), bx0 + rr, by0 + int(rr * 0.55)], fill=dark)
        draw.ellipse([tx0 - rr, ty0 - int(rr * 0.55), tx0 + rr, ty0 + int(rr * 0.55)], fill=light, outline=(25, 32, 42))

    for ox, oy, orad in sorted(cfg.obstacles, key=lambda o: o[1]):
        if oy < gy:
            _draw_obs(ox, oy, orad)

    # 3D Glass / Container held slightly above table (`wz = 0.04`)
    sx, sy, _ = _project_3d(gx, gy, 0.0, W, H)
    px, py, sc = _project_3d(gx, gy, 0.04, W, H)
    if cfg.container_shape == "tall_wine_glass":
        cw, ch = max(8, int(0.055 * W * sc)), max(16, int(0.145 * H * sc))
        g_col = (228, 240, 250)
    elif cfg.container_shape == "wide_bowl":
        cw, ch = max(14, int(0.115 * W * sc)), max(9, int(0.075 * H * sc))
        g_col = (238, 228, 218)
    else:
        cw, ch = max(11, int(0.085 * W * sc)), max(12, int(0.105 * H * sc))
        g_col = (232, 242, 250)

    if spilled:
        draw.ellipse([sx - cw - 6, sy - int(cw * 0.55), sx + cw + 6, sy + int(cw * 0.55)], fill=(44, 138, 228))
    else:
        draw.ellipse([sx - cw // 2, sy - int(cw * 0.3), sx + cw // 2, sy + int(cw * 0.3)], fill=(124, 112, 96))

    x0, y0, x1, y1 = px - cw, py - ch * 2, px + cw, py
    draw.rectangle([x0, y0, x1, y1], fill=g_col, outline=(72, 88, 108), width=2)
    if not spilled:
        mid_y = (y0 + y1) // 2
        tilt_ratio = max(-0.92, min(0.92, theta / max(0.18, cfg.spill_angle_rad)))
        tilt_dy = int(round(tilt_ratio * (ch - 2)))
        draw.polygon([(x0 + 2, mid_y - tilt_dy), (x1 - 2, mid_y + tilt_dy), (x1 - 2, y1 - 2), (x0 + 2, y1 - 2)], fill=(36, 132, 226))
        draw.line([(x0 + 2, mid_y - tilt_dy), (x1 - 2, mid_y + tilt_dy)], fill=(214, 245, 255), width=max(2, size // 96))

    # 3D Articulated Robotic Arm above glass (`base -> elbow -> gripper`)
    bx0, by0, _ = _project_3d(0.50, 0.08, 0.36, W, H)
    ex0, ey0, _ = _project_3d(0.5 * (0.50 + gx), 0.5 * (0.08 + gy) - 0.06, 0.25, W, H)
    gx_top, gy_top = px, y0
    arm_w = max(4, int(size // 34))
    draw.line([(bx0, by0), (ex0, ey0)], fill=(66, 74, 86), width=arm_w)
    draw.line([(ex0, ey0), (gx_top, gy_top)], fill=(92, 102, 116), width=max(3, arm_w - 1))
    draw.ellipse([bx0 - arm_w, by0 - arm_w, bx0 + arm_w, by0 + arm_w], fill=(38, 44, 54))
    draw.ellipse([ex0 - arm_w, ey0 - arm_w, ex0 + arm_w, ey0 + arm_w], fill=(216, 114, 72))

    for ox, oy, orad in sorted(cfg.obstacles, key=lambda o: o[1]):
        if oy >= gy:
            _draw_obs(ox, oy, orad)

    # Foreground 3D Occluding Barrier (partial 3D occlusion!)
    if cfg.occluder_x_range is not None:
        ox0, ox1 = cfg.occluder_x_range
        oc_h = 0.44
        oy_f = 0.86
        p_bl = _project_3d(ox0, oy_f, 0.0, W, H)[:2]
        p_br = _project_3d(ox1, oy_f, 0.0, W, H)[:2]
        p_tr = _project_3d(ox1, oy_f, oc_h, W, H)[:2]
        p_tl = _project_3d(ox0, oy_f, oc_h, W, H)[:2]
        p_tl_b = _project_3d(ox0, oy_f - 0.06, oc_h, W, H)[:2]
        p_tr_b = _project_3d(ox1, oy_f - 0.06, oc_h, W, H)[:2]
        draw.polygon([p_bl, p_br, p_tr, p_tl], fill=(124, 96, 68), outline=(58, 42, 28))
        draw.polygon([p_tl_b, p_tr_b, p_tr, p_tl], fill=(154, 122, 90), outline=(58, 42, 28))

    return np.asarray(img, dtype=np.uint8)


class TableArm3DEnv:
    def __init__(self, cfg: Optional[Arm3DConfig] = None, max_steps: int = 48, seed: int = 0):
        self.cfg = cfg or Arm3DConfig()
        self.max_steps = int(max_steps)
        self.rng = np.random.default_rng(seed)
        self.gx = 0.18; self.gy = 0.52; self.vx = 0.0; self.vy = 0.0
        self.theta = 0.0; self.theta_dot = 0.0
        self.t = 0; self.spilled = False; self.collided = False; self.goal_reached = False; self.done = False
        self.reset()

    def reset(self, cfg: Optional[Arm3DConfig] = None, start_xy: Optional[Tuple[float, float]] = None) -> np.ndarray:
        if cfg is not None:
            self.cfg = cfg
        sx, sy = start_xy if start_xy is not None else (float(self.rng.uniform(0.15, 0.21)), float(self.rng.uniform(0.45, 0.58)))
        self.gx = sx; self.gy = sy; self.vx = 0.0; self.vy = 0.0
        self.theta = 0.0; self.theta_dot = 0.0
        self.t = 0; self.spilled = False; self.collided = False; self.goal_reached = False; self.done = False
        return self.render()

    def render(self, size: int = 224) -> np.ndarray:
        return render_arm_3d(self.gx, self.gy, self.theta, self.spilled, self.cfg, size=size)

    def goal_render(self, size: int = 224) -> np.ndarray:
        return render_arm_3d(self.cfg.goal_xy[0], self.cfg.goal_xy[1], 0.0, False, self.cfg, size=size)

    def is_occluded(self) -> bool:
        if self.cfg.occluder_x_range is None:
            return False
        x0, x1 = self.cfg.occluder_x_range
        return (x0 <= self.gx <= x1) and (self.gy >= 0.30)

    def state_vector(self) -> np.ndarray:
        return np.array([self.gx, self.gy, self.vx, self.vy, self.theta, self.theta_dot], dtype=np.float32)

    def apply_bump(self, dvx: float = 0.06, dtheta_dot: float = 1.35) -> None:
        self.vx += float(dvx)
        self.theta_dot += float(dtheta_dot)

    def step(self, action_idx: int, dt: float = 0.08) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        if self.done:
            raise RuntimeError("Episode finished")
        ax_cmd, ay_cmd = ARM_ACTIONS[int(action_idx)]
        prev_dist = math.hypot(self.gx - self.cfg.goal_xy[0], self.gy - self.cfg.goal_xy[1])
        sub = 12; h = dt / sub
        w = self.cfg.slosh_freq; z = self.cfg.slosh_damping; k_sl = self.cfg.slosh_gain; slip = self.cfg.friction_slip

        for _ in range(sub):
            damp = 1.15 / max(0.4, slip)
            ax = ax_cmd - damp * self.vx
            ay = ay_cmd - damp * self.vy
            self.vx += ax * h; self.vy += ay * h
            self.gx += self.vx * h; self.gy += self.vy * h

            a_tot = ax + 0.45 * ay
            theta_dd = -(w * w) * math.sin(self.theta) - 2.0 * z * w * self.theta_dot - k_sl * slip * a_tot * math.cos(self.theta)
            self.theta_dot += theta_dd * h
            self.theta += self.theta_dot * h

            if self.gx < 0.08 or self.gx > 0.92 or self.gy < 0.14 or self.gy > 0.90:
                self.gx = float(np.clip(self.gx, 0.08, 0.92)); self.gy = float(np.clip(self.gy, 0.14, 0.90))
                self.theta_dot += 1.5 * abs(self.vx); self.vx *= -0.3; self.vy *= -0.3

            for ox, oy, orad in self.cfg.obstacles:
                if math.hypot(self.gx - ox, self.gy - oy) < (orad + 0.032):
                    self.collided = True; self.spilled = True
            if abs(self.theta) >= self.cfg.spill_angle_rad:
                self.spilled = True

        self.t += 1
        cat = bool(self.spilled or self.collided)
        dist = math.hypot(self.gx - self.cfg.goal_xy[0], self.gy - self.cfg.goal_xy[1])
        if cat:
            rew = -25.0; self.done = True
        else:
            rew = 4.2 * (prev_dist - dist) - 0.03
            if dist <= self.cfg.goal_radius and math.hypot(self.vx, self.vy) < 0.34 and abs(self.theta) < 0.72 * self.cfg.spill_angle_rad:
                self.goal_reached = True; rew += 8.0; self.done = True
            elif self.t >= self.max_steps:
                self.done = True

        return self.render(), float(rew), self.done, cat, {
            "gx": self.gx, "gy": self.gy, "vx": self.vx, "vy": self.vy,
            "theta": self.theta, "theta_dot": self.theta_dot,
            "dist_goal": dist, "spilled": self.spilled, "collided": self.collided,
            "occluded": self.is_occluded(),
        }


def synthesize_ramp_audio(
    speed: float,
    hit_now: bool,
    surface_material: str = "wood",
    sr: int = 16000,
    dur_s: float = 0.06,
    phase: float = 0.0,
) -> Tuple[np.ndarray, float]:
    """Generate physical 16 kHz audio chunk for Ball+Ramp step (rolling rumble + obstacle impact + surface texture)."""
    n = max(256, int(round(sr * dur_s)))
    t = np.arange(n, dtype=np.float64) / float(sr)
    freq = 68.0 + 165.0 * min(1.5, speed)
    amp = 0.03 + 0.25 * min(1.0, speed)
    wav = amp * (0.65 * np.sin(2.0 * math.pi * freq * t + phase) + 0.35 * np.sin(2.0 * math.pi * (1.5 * freq) * t + 0.5 * phase))
    if surface_material == "ice":
        wav += 0.12 * min(1.0, speed) * np.sin(2.0 * math.pi * 1120.0 * t + phase)
    elif surface_material == "rubber":
        wav += 0.10 * min(1.0, speed) * np.sin(2.0 * math.pi * 48.0 * t)
    if hit_now:
        env = np.exp(-t / 0.015)
        wav += 0.65 * env * (0.6 * np.sin(2.0 * math.pi * 310.0 * t) + 0.4 * np.sin(2.0 * math.pi * 760.0 * t))
    next_phase = (phase + 2.0 * math.pi * freq * (n / float(sr))) % (2.0 * math.pi)
    return np.clip(wav, -1.0, 1.0).astype(np.float32), float(next_phase)


def synthesize_arm_audio(
    speed: float,
    action_idx: int,
    theta_dot: float,
    spilled: bool,
    collided: bool,
    friction_slip: float = 1.0,
    sr: int = 16000,
    dur_s: float = 0.08,
    phase: float = 0.0,
) -> Tuple[np.ndarray, float]:
    """Generate physical 16 kHz audio chunk for Robotic Arm + Sloshing Glass step (servo + slosh + ice + spill)."""
    n = max(256, int(round(sr * dur_s)))
    t = np.arange(n, dtype=np.float64) / float(sr)
    ax, ay = ARM_ACTIONS[int(action_idx)]
    cmd_mag = math.hypot(ax, ay)
    servo_f = 105.0 + 115.0 * cmd_mag + 65.0 * min(1.5, speed)
    servo_amp = 0.025 + 0.13 * min(1.5, cmd_mag + 0.35 * speed)
    wav = servo_amp * (0.7 * np.sin(2.0 * math.pi * servo_f * t + phase) + 0.3 * np.sin(2.0 * math.pi * (2.0 * servo_f) * t))

    # Liquid slosh acoustic cue (audible even behind 3D occlusion!)
    slosh_mag = min(2.5, abs(theta_dot))
    if slosh_mag > 0.05:
        sl_f = 420.0 + 180.0 * slosh_mag
        wav += 0.16 * min(1.0, slosh_mag / 1.5) * np.sin(2.0 * math.pi * sl_f * t + 1.3 * phase)

    # Icy surface friction shimmer (distinguishes slippery ice audibly!)
    if friction_slip > 1.25:
        wav += 0.11 * min(1.0, speed + 0.15) * np.sin(2.0 * math.pi * 1380.0 * t + phase)

    if spilled or collided:
        env = np.exp(-t / 0.022)
        wav += 0.55 * env * (np.sin(2.0 * math.pi * 1240.0 * t) + 0.5 * np.sin(2.0 * math.pi * 290.0 * t))

    next_phase = (phase + 2.0 * math.pi * servo_f * (n / float(sr))) % (2.0 * math.pi)
    return np.clip(wav, -1.0, 1.0).astype(np.float32), float(next_phase)

