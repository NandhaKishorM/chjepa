"""Unit tests for the `chjepa` PyPI package API and demo replicators."""

from __future__ import annotations

import numpy as np
import torch


def test_chjepa_imports_and_core_components() -> None:
    import chjepa
    from chjepa import (
        Arm3DConfig,
        AudioSpecEncoder,
        BallRamp3DEnv,
        CHJEPADemo,
        ConvJEPAEncoder,
        HierarchicalPlanningDemo,
        MultimodalUncertaintyDemo,
        OcclusionBeliefFilter,
        OODAdaptationDemo,
        PhysicsPredictionDemo,
        FlagshipWorldModelDemo,
        Ramp3DConfig,
        TableArm3DEnv,
        compute_collapse_metrics,
        jepa_infonce_vicreg_loss,
        synthesize_arm_audio,
    )

    assert chjepa.__version__ == "0.1.0"
    assert hasattr(CHJEPADemo, "run_all")
    assert hasattr(PhysicsPredictionDemo, "run")
    assert hasattr(MultimodalUncertaintyDemo, "run")
    assert hasattr(HierarchicalPlanningDemo, "run")
    assert hasattr(OODAdaptationDemo, "run")
    assert hasattr(FlagshipWorldModelDemo, "run")

    # Quick offline simulator + audio + anti-collapse + occlusion belief smoke test
    e_r = BallRamp3DEnv(Ramp3DConfig(obstacle_pos=(0.52, 0.50), obstacle_shape="peg"), seed=0)
    f0 = e_r.reset()
    assert f0.shape == (224, 224, 3)

    e_a = TableArm3DEnv(Arm3DConfig(occluder_x_range=(0.40, 0.58)), seed=0)
    fa = e_a.reset()
    assert fa.shape == (224, 224, 3)

    wav, _ = synthesize_arm_audio(0.25, 1, 0.4, False, False, 1.0)
    aud = AudioSpecEncoder().encode(wav)
    assert aud.shape == (20,)

    enc = ConvJEPAEncoder(d_z=64)
    x = torch.rand(16, 6, 64, 64)
    z = enc(x)
    loss, _, _ = jepa_infonce_vicreg_loss(z, z.detach(), z)
    assert float(loss) >= 0.0
    rep = compute_collapse_metrics(z.detach().numpy())
    assert not rep["collapsed"]

    filt = OcclusionBeliefFilter(d_sub=8)
    zb, _, _ = filt.filter_trajectory(np.ones((6, 8)), np.eye(8), np.zeros(8), np.array([1.0, 1.0, 0.1, 0.1, 1.0, 1.0]))
    assert zb.shape == (6, 8)
