"""Visual 2D/3D-projected Newtonian Physics & Fluid-Slosh Robotic Arm Simulator.

No physics equations are ever exposed to the learning models — the AI observes ONLY
rendered `64x64x3` RGB visual frames (stacked 2-frame history `6x64x64` for velocity perception)
and action commands. Internal ground-truth coordinates exist strictly for physics integration
and scientific evaluation metrics.

Provides two coupled physical environments in one tabletop room:
  1. `BallRampEnv`: Inclined ramp + flat tabletop + friction + rectangular/circular obstacles
     with realistic contact micro-uncertainty producing genuinely multimodal branching futures
     (Future A: deflect left/up, B: deflect right/down, C: stop/rebound, D: clear/pass).
  2. `TableGlassArmEnv`: 2-link articulated robotic arm carrying a water-filled container across
     a table with obstacles and coupled damped-pendulum fluid slosh dynamics. Supports unseen OOD
     variants (tall narrow wine glass, wide bowl, icy low-friction table, unseen obstacles, and
     unexpected mid-episode bump perturbations).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageDraw

IMG_SIZE = 64

# Discrete control actions for robotic arm transport (x-accel, y-steer)
ARM_ACTIONS: List[Tuple[float, float]] = [
    (0.0, 0.0),     # 0: coast / damp
    (0.62, 0.0),    # 1: gentle push right
    (1.20, 0.0),    # 2: medium push right
    (2.35, 0.0),    # 3: aggressive jerk right (myopic fast reward, high delayed slosh risk!)
    (-0.58, 0.0),   # 4: gentle brake / anti-slosh counter-accel
    (-1.35, 0.0),   # 5: strong brake
    (0.55, 0.90),   # 6: steer up/forward + right (avoid obstacle)
    (0.55, -0.90),  # 7: steer down/back + right (avoid obstacle)
]
ARM_ACTION_NAMES = [
    "coast",
    "gentle_right",
    "medium_right",
    "aggressive_jerk_right",
    "gentle_brake",
    "strong_brake",
    "steer_up_right",
    "steer_down_right",
]


@dataclass
class RampConfig:
    ramp_angle_deg: float = 22.0
    ramp_end_x: float = 0.40
    friction: float = 0.08
    ball_radius: float = 0.042
    ball_color: Tuple[int, int, int] = (218, 98, 56)
    table_color: Tuple[int, int, int] = (214, 198, 172)
    obstacle_pos: Optional[Tuple[float, float]] = None  # (x, y) in tabletop [0..1] x [0..1]
    obstacle_size: Tuple[float, float] = (0.065, 0.11)  # half-width, half-height
    obstacle_color: Tuple[int, int, int] = (54, 78, 108)
    restitution: float = 0.62
    contact_jitter: float = 0.0  # Stochastic micro-perturbation at obstacle edge -> multimodal branching!


def _ramp_height(x: float, cfg: RampConfig) -> float:
    """Visual elevation for ramp side-view hint (visualized via slope line + shadow)."""
    if x >= cfg.ramp_end_x:
        return 0.0
    return (cfg.ramp_end_x - x) * math.tan(math.radians(cfg.ramp_angle_deg))


def render_ball_ramp_frame(
    bx: float,
    by: float,
    cfg: RampConfig,
    size: int = IMG_SIZE,
    goal_x: float = 0.88,
) -> np.ndarray:
    """Render top-down + angled-ramp tabletop scene into `(size, size, 3)` uint8 RGB."""
    img = Image.new("RGB", (size, size), (242, 238, 228))
    draw = ImageDraw.Draw(img)

    # Tabletop surface
    pad = int(0.04 * size)
    draw.rectangle([pad, pad, size - pad, size - pad], fill=cfg.table_color, outline=(165, 148, 124))

    # Inclined ramp zone on the left with diagonal slope shading lines
    rx_end = int(cfg.ramp_end_x * size)
    draw.rectangle([pad, pad, rx_end, size - pad], fill=(186, 166, 138), outline=(138, 118, 92))
    for k in range(pad + 4, rx_end, max(3, size // 16)):
        shade = max(120, min(200, int(150 + 40 * (k / max(1, rx_end)))))
        draw.line([(k, pad + 2), (k, size - pad - 2)], fill=(shade, shade - 16, shade - 36), width=1)
    # Ramp lip indicator
    draw.line([(rx_end, pad), (rx_end, size - pad)], fill=(115, 95, 72), width=max(1, size // 48))

    # Target zone line on far right
    gx = int(goal_x * size)
    draw.line([(gx, pad + 2), (gx, size - pad - 2)], fill=(70, 145, 98), width=max(1, size // 48))

    # Obstacle if present
    if cfg.obstacle_pos is not None:
        ox, oy = cfg.obstacle_pos
        hw, hh = cfg.obstacle_size
        x0, y0 = int((ox - hw) * size), int((oy - hh) * size)
        x1, y1 = int((ox + hw) * size), int((oy + hh) * size)
        draw.rectangle([x0, y0, x1, y1], fill=cfg.obstacle_color, outline=(28, 40, 56))

    # Ball with height-dependent shadow for 3D visual cue of ramp elevation
    elev = _ramp_height(bx, cfg)
    cx, cy = int(bx * size), int(by * size)
    rad = max(2, int(cfg.ball_radius * size))
    sh_off = max(1, int(elev * size * 0.25))
    draw.ellipse([cx - rad + sh_off, cy - rad + sh_off, cx + rad + sh_off, cy + rad + sh_off], fill=(125, 112, 95))
    draw.ellipse([cx - rad, cy - rad, cx + rad, cy + rad], fill=cfg.ball_color, outline=(120, 42, 22))
    # Specular highlight
    hr = max(1, rad // 3)
    draw.ellipse([cx - rad // 2, cy - rad // 2, cx - rad // 2 + hr, cy - rad // 2 + hr], fill=(252, 210, 185))

    return np.asarray(img, dtype=np.uint8)


class BallRampEnv:
    """Newtonian Ball + Ramp + Obstacle simulator for Exp 1 (Physics), Exp 2 (Uncertainty), Exp 4 (OOD)."""

    def __init__(self, cfg: Optional[RampConfig] = None, seed: int = 0):
        self.cfg = cfg or RampConfig()
        self.rng = np.random.default_rng(seed)
        self.reset()

    def reset(
        self,
        bx: Optional[float] = None,
        by: Optional[float] = None,
        vx: float = 0.0,
        vy: float = 0.0,
        cfg: Optional[RampConfig] = None,
    ) -> np.ndarray:
        if cfg is not None:
            self.cfg = cfg
        self.bx = float(bx if bx is not None else self.rng.uniform(0.10, 0.22))
        self.by = float(by if by is not None else self.rng.uniform(0.32, 0.68))
        self.vx = float(vx)
        self.vy = float(vy)
        self.t = 0
        self.hit_obstacle = False
        self.prev_frame = render_ball_ramp_frame(self.bx, self.by, self.cfg)
        self.curr_frame = self.prev_frame.copy()
        return self.get_obs()

    def get_obs(self) -> np.ndarray:
        """Return `(6, 64, 64)` float32 stacked `[prev_frame, curr_frame]` in `[0, 1]`."""
        f0 = self.prev_frame.transpose(2, 0, 1).astype(np.float32) / 255.0
        f1 = self.curr_frame.transpose(2, 0, 1).astype(np.float32) / 255.0
        return np.concatenate([f0, f1], axis=0)

    def state_vector(self) -> np.ndarray:
        """Ground-truth physical state (ONLY for evaluation / linear probes, NEVER seen in training!)."""
        return np.array([self.bx, self.by, self.vx, self.vy, 1.0 if self.hit_obstacle else 0.0], dtype=np.float32)

    def step(self, push_ax: float = 0.0, push_ay: float = 0.0, dt: float = 0.06) -> Tuple[np.ndarray, Dict[str, Any]]:
        self.prev_frame = self.curr_frame
        substeps = 10
        h = dt / substeps
        g = 1.65  # Scaled tabletop gravity in [0, 1] world units/s^2
        alpha = math.radians(self.cfg.ramp_angle_deg)
        r = self.cfg.ball_radius

        for _ in range(substeps):
            ax = float(push_ax)
            ay = float(push_ay)
            if self.bx < self.cfg.ramp_end_x:
                # Rolling solid sphere acceleration down ramp: (5/7) g sin(alpha) cos(alpha)
                ax += (5.0 / 7.0) * g * math.sin(alpha) * math.cos(alpha)
                f_n = g * math.cos(alpha)
            else:
                f_n = g

            speed = math.hypot(self.vx, self.vy)
            if speed > 1e-4:
                drag = self.cfg.friction * f_n
                ax -= drag * (self.vx / speed)
                ay -= drag * (self.vy / speed)

            self.vx += ax * h
            self.vy += ay * h
            if speed < 0.012 and self.bx >= self.cfg.ramp_end_x and abs(push_ax) < 0.05 and abs(push_ay) < 0.05:
                self.vx *= 0.85
                self.vy *= 0.85

            self.bx += self.vx * h
            self.by += self.vy * h

            # Table boundary walls
            if self.by < 0.08:
                self.by = 0.08
                self.vy = abs(self.vy) * 0.65
            elif self.by > 0.92:
                self.by = 0.92
                self.vy = -abs(self.vy) * 0.65
            if self.bx < 0.06:
                self.bx = 0.06
                self.vx = abs(self.vx) * 0.65
            elif self.bx > 0.93:
                self.bx = 0.93
                self.vx = -abs(self.vx) * 0.45

            # Elastic-inelastic collision with obstacle + realistic micro-contact uncertainty
            if self.cfg.obstacle_pos is not None:
                ox, oy = self.cfg.obstacle_pos
                hw, hh = self.cfg.obstacle_size
                closest_x = min(max(self.bx, ox - hw), ox + hw)
                closest_y = min(max(self.by, oy - hh), oy + hh)
                dx = self.bx - closest_x
                dy = self.by - closest_y
                dist = math.hypot(dx, dy)
                if dist < r:
                    self.hit_obstacle = True
                    # Subtle micro-perturbation at near-head-on corner contact creates multimodal Left/Right/Stop branches!
                    if dist < 1e-5:
                        nx, ny = -1.0, 0.0
                    else:
                        nx, ny = dx / dist, dy / dist
                    if self.cfg.contact_jitter > 0.0 and abs(self.by - oy) < 0.085:
                        # Micro-imperfection / round-post contact creates genuine Left/Right/Stop multimodal branches
                        jit = float(self.rng.normal(0.0, self.cfg.contact_jitter))
                        # Also curve normal slightly by vertical offset relative to obstacle edge
                        ny = max(-0.96, min(0.96, ny + 1.8 * (self.by - oy) / max(0.03, hh) + jit))
                        nm = math.hypot(nx, ny)
                        nx, ny = nx / nm, ny / nm

                    overlap = r - dist
                    self.bx += nx * (overlap + 1e-3)
                    self.by += ny * (overlap + 1e-3)
                    vn = self.vx * nx + self.vy * ny
                    if vn < 0.0:
                        e = self.cfg.restitution
                        self.vx -= (1.0 + e) * vn * nx
                        self.vy -= (1.0 + e) * vn * ny
                        if abs(ny) > 0.14:
                            self.vy += math.copysign(0.34 * max(0.25, speed), ny)
                            self.vx = max(self.vx, 0.14 * speed)

        self.t += 1
        self.curr_frame = render_ball_ramp_frame(self.bx, self.by, self.cfg)
        return self.get_obs(), {
            "bx": self.bx,
            "by": self.by,
            "vx": self.vx,
            "vy": self.vy,
            "hit_obstacle": self.hit_obstacle,
        }

    def classify_outcome(self, ox: float, oy: float) -> str:
        """Classify final physical branch for Exp 2 evaluation: Future A/B/C/D."""
        if self.bx > ox + self.cfg.obstacle_size[0] + 0.05:
            if not self.hit_obstacle:
                return "D_pass_clean"
            return "A_left" if self.by > oy else "B_right"
        if self.hit_obstacle and self.bx <= ox:
            if abs(self.by - oy) > self.cfg.obstacle_size[1] + 0.05:
                return "A_left" if self.by > oy else "B_right"
            return "C_stop"
        return "A_left" if self.by > oy + 0.04 else ("B_right" if self.by < oy - 0.04 else "C_stop")


@dataclass
class TableArmConfig:
    container_shape: str = "standard_mug"  # "standard_mug" | "tall_wine_glass" | "wide_bowl"
    spill_angle_rad: float = 0.42          # ~24 deg for standard mug; tall glass = 0.22 rad (~12.6 deg)!
    slosh_freq: float = 4.2                # natural frequency rad/s
    slosh_damping: float = 0.11            # fluid damping ratio
    slosh_gain: float = 5.2                # acceleration -> slosh coupling
    friction_slip: float = 1.0             # >1.0 on icy surface (acceleration/glide multiplies!)
    table_color: Tuple[int, int, int] = (212, 195, 170)
    obstacles: List[Tuple[float, float, float]] = field(default_factory=list)  # [(ox, oy, rad)]
    obstacle_color: Tuple[int, int, int] = (64, 72, 86)
    goal_xy: Tuple[float, float] = (0.82, 0.52)
    goal_radius: float = 0.085


def render_glass_arm_frame(
    gx: float,
    gy: float,
    theta: float,
    spilled: bool,
    cfg: TableArmConfig,
    size: int = IMG_SIZE,
) -> np.ndarray:
    """Render 2-link robotic arm + container + tilted water meniscus + table obstacles into `(size, size, 3)` RGB."""
    img = Image.new("RGB", (size, size), (244, 240, 232))
    draw = ImageDraw.Draw(img)

    pad = int(0.04 * size)
    draw.rectangle([pad, pad, size - pad, size - pad], fill=cfg.table_color, outline=(160, 145, 122))

    # Goal pad on right side
    tx, ty = int(cfg.goal_xy[0] * size), int(cfg.goal_xy[1] * size)
    tr = max(3, int(cfg.goal_radius * size))
    draw.ellipse([tx - tr, ty - tr, tx + tr, ty + tr], fill=(176, 218, 190), outline=(45, 115, 76))

    # Table obstacles
    for ox, oy, orad in cfg.obstacles:
        px, py, pr = int(ox * size), int(oy * size), max(2, int(orad * size))
        draw.ellipse([px - pr, py - pr, px + pr, py + pr], fill=cfg.obstacle_color, outline=(30, 34, 42))

    # 2-link Robotic Arm from top-center base `(0.5, 0.06)` to gripper `(gx, gy)`
    bx, by = int(0.50 * size), int(0.06 * size)
    ex, ey = int((0.5 * 0.50 + 0.5 * gx) * size), int((0.5 * 0.06 + 0.5 * gy) * size - 0.08 * size)
    px, py = int(gx * size), int(gy * size)
    draw.line([(bx, by), (ex, ey)], fill=(75, 82, 92), width=max(2, size // 24))
    draw.line([(ex, ey), (px, py)], fill=(96, 104, 116), width=max(2, size // 28))
    draw.ellipse([bx - 2, by - 2, bx + 2, by + 2], fill=(40, 44, 52))
    draw.ellipse([ex - 2, ey - 2, ex + 2, ey + 2], fill=(210, 115, 78))

    # Container geometry & visible tilted water surface (crisp high-contrast meniscus for visual slosh perception)
    if cfg.container_shape == "tall_wine_glass":
        cw, ch = max(6, size // 9), max(10, size // 5)
        glass_col = (232, 240, 248)
    elif cfg.container_shape == "wide_bowl":
        cw, ch = max(10, size // 5), max(6, size // 9)
        glass_col = (236, 230, 222)
    else:
        cw, ch = max(8, size // 7), max(8, size // 7)
        glass_col = (235, 242, 248)

    if spilled:
        draw.ellipse([px - cw - 3, py - 2, px + cw + 3, py + ch + 3], fill=(48, 134, 212))

    x0, y0, x1, y1 = px - cw // 2, py - ch // 2, px + cw // 2, py + ch // 2
    draw.rectangle([x0, y0, x1, y1], fill=glass_col, outline=(72, 86, 102))
    if not spilled:
        mid_y = (y0 + y1) // 2
        tilt_ratio = max(-0.95, min(0.95, theta / max(0.20, cfg.spill_angle_rad)))
        tilt_dy = int(round(tilt_ratio * (ch // 2 - 1)))
        water_poly = [(x0 + 1, mid_y - tilt_dy), (x1 - 1, mid_y + tilt_dy), (x1 - 1, y1 - 1), (x0 + 1, y1 - 1)]
        draw.polygon(water_poly, fill=(36, 132, 226))
        draw.line([(x0 + 1, mid_y - tilt_dy), (x1 - 1, mid_y + tilt_dy)], fill=(210, 244, 255), width=2)

    return np.asarray(img, dtype=np.uint8)


class TableGlassArmEnv:
    """Robotic Arm + Sloshing Water Glass transport POMDP for Exp 3 (Planning) & Exp 4 (OOD)."""

    def __init__(self, cfg: Optional[TableArmConfig] = None, max_steps: int = 36, seed: int = 0):
        self.cfg = cfg or TableArmConfig()
        self.max_steps = int(max_steps)
        self.rng = np.random.default_rng(seed)
        self.reset()

    def reset(
        self,
        cfg: Optional[TableArmConfig] = None,
        start_xy: Optional[Tuple[float, float]] = None,
    ) -> np.ndarray:
        if cfg is not None:
            self.cfg = cfg
        sx, sy = start_xy if start_xy is not None else (float(self.rng.uniform(0.15, 0.21)), float(self.rng.uniform(0.46, 0.58)))
        self.gx = sx
        self.gy = sy
        self.vx = 0.0
        self.vy = 0.0
        self.theta = 0.0       # fluid slosh tilt angle (rad)
        self.theta_dot = 0.0   # slosh angular velocity
        self.t = 0
        self.spilled = False
        self.collided = False
        self.goal_reached = False
        self.done = False
        self.prev_frame = render_glass_arm_frame(self.gx, self.gy, self.theta, self.spilled, self.cfg)
        self.curr_frame = self.prev_frame.copy()
        return self.get_obs()

    def get_obs(self) -> np.ndarray:
        f0 = self.prev_frame.transpose(2, 0, 1).astype(np.float32) / 255.0
        f1 = self.curr_frame.transpose(2, 0, 1).astype(np.float32) / 255.0
        return np.concatenate([f0, f1], axis=0)

    def goal_obs(self) -> np.ndarray:
        """Render clean upright goal image `(6, 64, 64)` at the target pad."""
        gf = render_glass_arm_frame(self.cfg.goal_xy[0], self.cfg.goal_xy[1], 0.0, False, self.cfg)
        g = gf.transpose(2, 0, 1).astype(np.float32) / 255.0
        return np.concatenate([g, g], axis=0)

    def state_vector(self) -> np.ndarray:
        return np.array([self.gx, self.gy, self.vx, self.vy, self.theta, self.theta_dot], dtype=np.float32)

    def apply_bump(self, dvx: float = 0.08, dtheta_dot: float = 1.45) -> None:
        """External unexpected disturbance mid-episode (Exp 4 recovery test)."""
        self.vx += float(dvx)
        self.theta_dot += float(dtheta_dot)
        self.curr_frame = render_glass_arm_frame(self.gx, self.gy, self.theta, self.spilled, self.cfg)

    def step(self, action_idx: int, dt: float = 0.08) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        if self.done:
            raise RuntimeError("Episode finished; call reset()")
        self.prev_frame = self.curr_frame
        ax_cmd, ay_cmd = ARM_ACTIONS[int(action_idx)]
        prev_dist = math.hypot(self.gx - self.cfg.goal_xy[0], self.gy - self.cfg.goal_xy[1])

        substeps = 12
        h = dt / substeps
        w = self.cfg.slosh_freq
        z = self.cfg.slosh_damping
        k_slosh = self.cfg.slosh_gain
        slip = self.cfg.friction_slip

        for _ in range(substeps):
            # Arm kinematics with viscous damping & surface slip
            damp_v = 1.15 / max(0.4, slip)
            ax = ax_cmd - damp_v * self.vx
            ay = ay_cmd - damp_v * self.vy

            self.vx += ax * h
            self.vy += ay * h
            self.gx += self.vx * h
            self.gy += self.vy * h

            # Coupled damped slosh ODE driven by horizontal & lateral arm acceleration
            a_tot = ax + 0.45 * ay
            theta_dd = -(w * w) * math.sin(self.theta) - 2.0 * z * w * self.theta_dot - k_slosh * slip * a_tot * math.cos(self.theta)
            self.theta_dot += theta_dd * h
            self.theta += self.theta_dot * h

            # Keep inside table
            if self.gx < 0.08 or self.gx > 0.92 or self.gy < 0.14 or self.gy > 0.90:
                self.gx = float(np.clip(self.gx, 0.08, 0.92))
                self.gy = float(np.clip(self.gy, 0.14, 0.90))
                self.theta_dot += 1.5 * abs(self.vx)
                self.vx *= -0.3
                self.vy *= -0.3

            # Obstacle collision
            for ox, oy, orad in self.cfg.obstacles:
                if math.hypot(self.gx - ox, self.gy - oy) < (orad + 0.032):
                    self.collided = True
                    self.spilled = True

            if abs(self.theta) >= self.cfg.spill_angle_rad:
                self.spilled = True

        self.t += 1
        catastrophe = bool(self.spilled or self.collided)
        dist = math.hypot(self.gx - self.cfg.goal_xy[0], self.gy - self.cfg.goal_xy[1])
        progress = prev_dist - dist

        reward = 0.0
        if catastrophe:
            reward = -25.0
            self.done = True
        else:
            reward = 4.2 * progress - 0.03
            if dist <= self.cfg.goal_radius and math.hypot(self.vx, self.vy) < 0.34 and abs(self.theta) < 0.72 * self.cfg.spill_angle_rad:
                self.goal_reached = True
                reward += 8.0
                self.done = True
            elif self.t >= self.max_steps:
                self.done = True

        self.curr_frame = render_glass_arm_frame(self.gx, self.gy, self.theta, self.spilled, self.cfg)
        return self.get_obs(), float(reward), self.done, catastrophe, {
            "gx": round(self.gx, 4),
            "gy": round(self.gy, 4),
            "vx": round(self.vx, 4),
            "theta": round(self.theta, 4),
            "theta_dot": round(self.theta_dot, 4),
            "dist_goal": round(dist, 4),
            "spilled": self.spilled,
            "collided": self.collided,
            "goal_reached": self.goal_reached,
        }
