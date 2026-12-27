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

    assert chjepa.__version__ == "0.1.3"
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


def test_practical_user_world_model_and_continual_agent() -> None:
    from chjepa import ContinualWorldAgent, JEPAWorldModel

    # 1. Practical user state/action sequence fitting, multimodal rollout, & counterfactual do(action)
    rng = np.random.default_rng(7)
    seqs, acts = [], []
    for ep in range(8):
        T = 16
        s = np.zeros((T, 4))
        a = np.zeros((T - 1, 2))
        for t in range(T - 1):
            a[t] = rng.normal(0.0, 0.4, size=2)
            s[t + 1, :2] = s[t, :2] + 0.1 * s[t, 2:]
            s[t + 1, 2:] = 0.85 * s[t, 2:] + a[t] + rng.normal(0.0, 0.02, size=2)
        seqs.append(s)
        acts.append(a)

    wm = JEPAWorldModel(latent_dim=4, n_particles=8).fit_sequences(seqs, actions=acts)
    z0 = wm.encode(seqs[0][:1])[0]
    trajs, probs = wm.rollout_multimodal(z0, steps=6, actions=np.ones((6, 2)))
    assert trajs.shape == (8, 7, 4)
    assert np.isclose(probs.sum(), 1.0)
    cf = wm.counterfactual(z0, np.ones((6, 2)), -np.ones((6, 2)))
    assert cf["final_divergence"] > 0.1

    # 2. Drop-in ContinualWorldAgent on custom environment + regime memory recall
    act_vecs = np.array([[-0.5, 0.0], [0.0, 0.0], [0.5, 0.0]])
    agent = ContinualWorldAgent(state_dim=2, n_actions=3, action_vectors=act_vecs, horizon=4)
    tr = []
    for _ in range(30):
        s = rng.uniform(-1, 1, size=2)
        ai = int(rng.integers(0, 3))
        sn = s + 0.2 * act_vecs[ai]
        tr.append((s, ai, sn))
    agent.fit_offline(tr)
    chosen = agent.select_action(np.array([0.0, 0.0]), reward_fn=lambda s, _: -abs(s[0] - 0.8))
    assert chosen == 2
    agent.save_regime(np.array([1.0, 0.0]), label="custom_world")
    assert agent.recall_regime(np.array([1.0, 0.1]))

    # 3. User CSV log & WAV audio loader inputs
    import csv, os, tempfile, wave
    with tempfile.TemporaryDirectory() as tmp:
        cp = os.path.join(tmp, "traj.csv")
        with open(cp, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["x", "y", "ax", "ay"])
            for t in range(10):
                w.writerow([0.1 * t, 0.05 * t, 0.2, 0.1])
        wm_csv = JEPAWorldModel(latent_dim=2, n_particles=4).fit_csv([cp], state_cols=["x", "y"], action_cols=["ax", "ay"])
        z_csv = wm_csv.encode(np.array([[0.0, 0.0]]))[0]
        assert wm_csv.rollout(z_csv, steps=3, actions=np.zeros((3, 2))).shape == (4, 2)

        wp = os.path.join(tmp, "sound.wav")
        with wave.open(wp, "wb") as wf:
            wf.setnchannels(1); wf.setsampwidth(2); wf.setframerate(16000)
            wf.writeframes((np.zeros(3200, dtype=np.int16)).tobytes())
        from chjepa import load_wav_chunks
        assert len(load_wav_chunks(wp, 5)) == 5

