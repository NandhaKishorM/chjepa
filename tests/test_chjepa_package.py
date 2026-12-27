"""Unit tests for the pure from-scratch `chjepa v0.2.0` PyPI package API and anti-shortcut audit."""

from __future__ import annotations

import glob
import os

import numpy as np
import torch


def test_chjepa_imports_and_pure_scratch_audit() -> None:
    import chjepa
    from chjepa import (
        Arm3DConfig,
        AudioSpecEncoder,
        BallRamp3DEnv,
        CHJEPADemo,
        ConvJEPAEncoder,
        FlagshipWorldModelDemo,
        HierarchicalPlanningDemo,
        MultimodalUncertaintyDemo,
        NeuralMDNRampJEPA,
        OcclusionBeliefFilter,
        OODAdaptationDemo,
        PhysicsPredictionDemo,
        PureScratchH9H10Agent,
        Ramp3DConfig,
        ScratchVideoMotionEncoder,
        ScratchWorldModel,
        TableArm3DEnv,
        compute_collapse_metrics,
        extract_scratch_ramp_episode,
        jepa_infonce_vicreg_loss,
        synthesize_arm_audio,
    )

    assert chjepa.__version__ == "0.2.0"
    assert hasattr(CHJEPADemo, "run_all")
    assert hasattr(PhysicsPredictionDemo, "run")
    assert hasattr(MultimodalUncertaintyDemo, "run")
    assert hasattr(HierarchicalPlanningDemo, "run")
    assert hasattr(OODAdaptationDemo, "run")
    assert hasattr(FlagshipWorldModelDemo, "run")

    # Strict AST first-principles audit across all package source files outside `sim3d.py`
    import ast
    pkg_dir = os.path.dirname(chjepa.__file__)
    for py_path in sorted(glob.glob(os.path.join(pkg_dir, "*.py"))):
        base = os.path.basename(py_path)
        if base == "sim3d.py":
            continue
        src = open(py_path, encoding="utf-8").read()
        tree = ast.parse(src, filename=base)
        for node in ast.walk(tree):
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                mod = getattr(node, "module", "") or ""
                names = [a.name for a in node.names]
                assert "transformers" not in mod.lower() and not any("transformers" in n.lower() for n in names), f"transformers imported in {base}"
                assert "_project_3d" not in names, f"_project_3d imported in {base}"
            elif isinstance(node, ast.Name):
                assert "dinov2" not in node.id.lower(), f"DINOv2 identifier in {base}: {node.id}"
                assert node.id != "_project_3d", f"_project_3d used in {base}"
            elif isinstance(node, ast.Attribute):
                assert "dinov2" not in node.attr.lower(), f"DINOv2 attribute in {base}: {node.attr}"
            elif isinstance(node, ast.Constant) and isinstance(node.value, str):
                # Ensure no HuggingFace model hub strings like facebook/dinov2
                assert "facebook/dinov2" not in node.value.lower(), f"Pretrained hub ID in {base}"
        assert "br > 115" not in src and "g_ex > 22" not in src, f"RGB color threshold rule found in {base}"

    # Pure from-scratch simulator + audio + vision + MDN + ScratchWorldModel smoke checks
    e_r = BallRamp3DEnv(Ramp3DConfig(obstacle_pos=(0.52, 0.50), obstacle_shape="peg"), seed=0)
    f0 = e_r.reset()
    assert f0.shape == (224, 224, 3)

    e_a = TableArm3DEnv(Arm3DConfig(occluder_x_range=(0.40, 0.58)), seed=0)
    fa = e_a.reset()
    assert fa.shape == (224, 224, 3)

    wav, _ = synthesize_arm_audio(0.25, 1, 0.4, False, False, 1.0)
    aud = AudioSpecEncoder().encode(wav)
    assert aud.shape == (20,)

    vis_enc = ScratchVideoMotionEncoder(size=128)
    vf, mot = vis_enc.encode_sequence(np.stack([f0, fa], axis=0))
    assert vf.shape == (2, vis_enc.dim) and mot.shape == (2,)

    wm_s = ScratchWorldModel(n_kp=3, d_app=16, d_dyn=28)
    x96 = torch.rand(2, 3, 96, 96)
    xhi = torch.rand(2, 3, 224, 224)
    kp, zd, za = wm_s.encode(xhi, xhi, xhi, x96, p1_96=x96, p2_96=x96)
    assert kp.shape == (2, 6) and zd.shape == (2, 28) and za.shape == (2, 16)

    mdn = NeuralMDNRampJEPA(d_z=28, n_modes=3)
    ramp_feat, _ = extract_scratch_ramp_episode(np.stack([f0, f0], axis=0), np.zeros((2, 20), dtype=np.float32))
    assert ramp_feat.shape == (2, 28)
    assert mdn.forward_gmm(torch.zeros(2, 28), torch.zeros(2, 4))[1].shape == (2, 3, 28)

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
    assert PureScratchH9H10Agent is not None


def test_practical_user_world_model_and_continual_agent() -> None:
    from chjepa import ContinualWorldAgent, JEPAWorldModel, VideoPhysicsScorer

    rng = np.random.default_rng(7)
    seqs, acts = [], []
    for _ in range(8):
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

    # Pure from-scratch VideoPhysicsScorer over RGB video arrays (0% DINOv2)
    clips = [rng.integers(0, 255, size=(6, 64, 64, 3), dtype=np.uint8) for _ in range(3)]
    scorer = VideoPhysicsScorer(latent_dim=8, horizon_jump=2).fit_normal_videos(clips)
    sc = scorer.score_video(clips[0])
    assert "surprise_score" in sc and len(sc["estimated_visibility"]) == 6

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

    import csv
    import tempfile
    import wave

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
