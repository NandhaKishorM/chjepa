"""Unit tests for Newtonian + Fluid-Slosh physics simulator, collapse probes, and planners."""

import os
import sys
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from jepa_world.collapse_probes import compute_collapse_metrics, linear_probe_r2
from jepa_world.models import ConvJEPAEncoder, MultimodalPredictor, vicreg_loss
from jepa_world.physics_env import ARM_ACTIONS, BallRampEnv, RampConfig, TableArmConfig, TableGlassArmEnv


def test_ramp_acceleration_and_collision():
    env = BallRampEnv(RampConfig(ramp_angle_deg=24.0, friction=0.06), seed=0)
    env.reset(bx=0.12, by=0.50)
    vxs = []
    for _ in range(15):
        _, inf = env.step()
        vxs.append(inf["vx"])
    assert vxs[-1] > vxs[0] > 0.0, "Ball must accelerate down the ramp"

    # With obstacle in path, ball must collide and deflect/stop
    env_obs = BallRampEnv(RampConfig(ramp_angle_deg=24.0, obstacle_pos=(0.55, 0.50), obstacle_size=(0.05, 0.07), contact_jitter=0.4), seed=1)
    env_obs.reset(bx=0.14, by=0.51)
    hit = False
    for _ in range(32):
        _, inf = env_obs.step()
        if inf["hit_obstacle"]:
            hit = True
    assert hit, "Ball aimed at obstacle must register physical contact"


def test_arm_slosh_catastrophe_and_safe_transport():
    # Aggressive jerk must spill standard mug
    e_bad = TableGlassArmEnv(TableArmConfig(), max_steps=36, seed=0)
    e_bad.reset(start_xy=(0.18, 0.52))
    for _ in range(15):
        if e_bad.done:
            break
        _, _, _, cat, _ = e_bad.step(3)  # aggressive_jerk_right
    assert e_bad.spilled and not e_bad.goal_reached

    # Smooth gentle + brake reaches goal without spilling
    e_ok = TableGlassArmEnv(TableArmConfig(), max_steps=36, seed=0)
    e_ok.reset(start_xy=(0.18, 0.52))
    for a in [1] * 18 + [4] * 3 + [0] * 15:
        if e_ok.done:
            break
        e_ok.step(a)
    assert e_ok.goal_reached and not e_ok.spilled


def test_collapse_metrics_and_models():
    rng = np.random.default_rng(0)
    Z_good = rng.normal(size=(200, 64))
    Z_good /= np.linalg.norm(Z_good, axis=1, keepdims=True)
    m_good = compute_collapse_metrics(Z_good)
    assert not m_good["collapsed"] and m_good["effective_rank"] > 30.0

    Z_bad = np.ones((200, 64)) + rng.normal(scale=1e-4, size=(200, 64))
    m_bad = compute_collapse_metrics(Z_bad)
    assert m_bad["collapsed"]

    # Linear probe sanity
    Y = Z_good[:, :3] @ np.array([[1.0, 0.0], [0.5, 1.0], [0.0, -0.8]])
    r2 = linear_probe_r2(Z_good[:150], Y[:150], Z_good[150:], Y[150:])
    assert r2["dim_0_r2"] > 0.95

    enc = ConvJEPAEncoder(6, 64)
    mm = MultimodalPredictor(64, 4, n_modes=6)
    x = torch.randn(4, 6, 64, 64)
    z = enc(x)
    zm, mp = mm(z, torch.zeros(4, 4))
    assert zm.shape == (4, 6, 64) and mp.shape == (4, 6)
    loss, _, _ = vicreg_loss(z, z.roll(1, dims=0))
    assert torch.isfinite(loss)


if __name__ == "__main__":
    test_ramp_acceleration_and_collision()
    test_arm_slosh_catastrophe_and_safe_transport()
    test_collapse_metrics_and_models()
    print("ALL PHYSICS & JEPA UNIT TESTS PASSED!")
