# CH-JEPA (`chjepa`)

**Causal-Hierarchical Audio-Visual World Model (`DINOv2` + `Ex-BMDP` + `Kernel-CME` + `CVaR MPC` + `H10 Continual Memory`)**

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/python-3.9%2B-blue.svg)](pyproject.toml)

### How It Works

**CH-JEPA** learns a self-supervised physical world model directly from high-resolution (`224×224`) RGB video, `16 kHz` acoustic spectrograms, and action commands — without exposing simulator physics equations during training:

1. **Anti-Collapse & Domain-Invariant Visual Encoding**: Uses Euclidean `InfoNCE + VICReg` (`effective_rank = 33.96/64`) alongside tabletop median-subtracted `16×16` `DINOv2-small` spatial patch deltas so representations stay invariant across unseen floor textures, container geometries, and background lighting.
2. **Causal Controllable Subspace (`Ex-BMDP`)**: Extracts action- and motion-explainable latent transitions ($\Delta \mathbf{z}_t$) via SVD, automatically placing static spurious background confounders in the nullspace to enable accurate counterfactual `do(...)` rollouts.
3. **Multimodal Future Prediction (`Kernel-CME`)**: Propagates $K=16$ coherent particle rollouts conditioned on local transition density rather than averaging stochastic collisions into impossible middle paths (`100%` mode recall).
4. **Partial 3D Occlusion Belief (`Audio + Vision`)**: Detects active visual patch loss behind 3D barriers (`OcclusionBeliefFilter`), gates out corrupted frames, and maintains trajectory & fluid-slosh tracking via learned dynamics + efference-copy `16 kHz` audio isolation.
5. **Hierarchical Risk-Sensitive Control & Zero-Backprop Adaptation (`H9/H10`)**: Combines a Level-1 Macro A* waypoint planner over RGB visual costmaps with a Level-2 Micro `CVaR_0.22` MPC controller, while `CUSUM + EWRLS` + a consolidated `RegimeMemorySlot` bank adapt online to unfamiliar physics in milliseconds without catastrophic forgetting.

![CH-JEPA 7 Open Problems Benchmark Dashboard](https://raw.githubusercontent.com/NandhaKishorM/chjepa/main/artifacts/ch_jepa_7_problems_dashboard.png)

---

## Result Videos (All 5 Demonstrations)

Click any animated preview below to open the full **1280×720 HD MP4 with synchronized 16 kHz physical audio**:

### 1. Can AI Predict Physics? *(Long-Horizon Prediction & Counterfactuals)*
Observes only 2 frames (`t=0, 1`), predicts the full 24-step curved ramp acceleration, obstacle impact, stop point, and counterfactual `do(No Obstacle)` path **before the ball moves** (`0.1205` vs. `0.3275` persistence error).

[![Video 1: Can AI Predict Physics?](https://raw.githubusercontent.com/NandhaKishorM/chjepa/main/videos/previews/Video1.gif)](https://github.com/NandhaKishorM/chjepa/blob/main/videos/Video1_Can_AI_Predict_Physics.mp4)

> [Open Video 1 MP4 (`videos/Video1_Can_AI_Predict_Physics.mp4`)](https://github.com/NandhaKishorM/chjepa/blob/main/videos/Video1_Can_AI_Predict_Physics.mp4)

---

### 2. AI Can Imagine What Happens Next *(Multimodal Uncertainty)*
Rolling toward a 3D cylindrical splitter peg: deterministic MSE-JEPA collapses to 1 trajectory (`30.0%` recall), while CH-JEPA Conditional Kernel-CME imagines all 16 branching futures (`A_left`, `B_right`, `C_stop`) with **`100.0%` mode recall** and **`0.0657` Brier score**.

[![Video 2: AI Can Imagine What Happens Next](https://raw.githubusercontent.com/NandhaKishorM/chjepa/main/videos/previews/Video2.gif)](https://github.com/NandhaKishorM/chjepa/blob/main/videos/Video2_AI_Can_Imagine_What_Happens_Next.mp4)

> [Open Video 2 MP4 (`videos/Video2_AI_Can_Imagine_What_Happens_Next.mp4`)](https://github.com/NandhaKishorM/chjepa/blob/main/videos/Video2_AI_Can_Imagine_What_Happens_Next.mp4)

---

### 3. From Prediction to Action *(Hierarchical Planning & 3D Occlusion)*
Level-1 Macro A* waypoints + Level-2 `CVaR_0.22` MPC transport water around obstacles (`100.0%` goal / `0.0%` spill vs. `100%` myopic spill) and track the glass behind an opaque 3D barrier (`100.0%` goal / `0.0%` spill).

[![Video 3: From Prediction to Action](https://raw.githubusercontent.com/NandhaKishorM/chjepa/main/videos/previews/Video3.gif)](https://github.com/NandhaKishorM/chjepa/blob/main/videos/Video3_From_Prediction_to_Action.mp4)

> [Open Video 3 MP4 (`videos/Video3_From_Prediction_to_Action.mp4`)](https://github.com/NandhaKishorM/chjepa/blob/main/videos/Video3_From_Prediction_to_Action.mp4)

---

### 4. AI Learns a World It Has Never Seen *(Zero-Backprop OOD & Continual Memory)*
With **0 gradient updates**, `H10 CUSUM + EWRLS` adapts online to a **Frictionless Icy Surface** (`1.65×` slip: `20% -> 83.3%` goal), **Tall Fragile Wine Glass** (`100%` goal / `0%` spill), and **Wide Bowl + Double Purple Obstacles** (`83.3–100%` goal / `0%` spill), while recalling prior regimes from long-term memory (`90–100%` retention).

[![Video 4: AI Learns a World It Has Never Seen](https://raw.githubusercontent.com/NandhaKishorM/chjepa/main/videos/previews/Video4.gif)](https://github.com/NandhaKishorM/chjepa/blob/main/videos/Video4_AI_Learns_a_World_It_Has_Never_Seen.mp4)

> [Open Video 4 MP4 (`videos/Video4_AI_Learns_a_World_It_Has_Never_Seen.mp4`)](https://github.com/NandhaKishorM/chjepa/blob/main/videos/Video4_AI_Learns_a_World_It_Has_Never_Seen.mp4)

---

### 5. I Solved JEPA — Full Demonstration *(Integrated Autonomous World Model)*
Simultaneous unseen environment (**Tall Wine Glass + Slippery Floor + Obstacle + Solid 3D Occluding Barrier + Unexpected `t=10` Bump**) showing live 3D camera, internal latent world model, and `16 kHz` audio telemetry simultaneously.

[![Video 5: I Solved JEPA — Full Demonstration](https://raw.githubusercontent.com/NandhaKishorM/chjepa/main/videos/previews/Video5.gif)](https://github.com/NandhaKishorM/chjepa/blob/main/videos/Video5_I_Solved_JEPA_Full_Demonstration.mp4)

> [Open Video 5 MP4 (`videos/Video5_I_Solved_JEPA_Full_Demonstration.mp4`)](https://github.com/NandhaKishorM/chjepa/blob/main/videos/Video5_I_Solved_JEPA_Full_Demonstration.mp4)

---

## Quickstart

### Install
```bash
pip install chjepa
```

### Replicate All 5 Demos in 2 Lines of Python
```python
from chjepa import CHJEPADemo

results = CHJEPADemo().run_all()
print(results)
```

### Replicate Any Individual Demo (or Render MP4 Videos)
```python
from chjepa import (
    PhysicsPredictionDemo,
    MultimodalUncertaintyDemo,
    HierarchicalPlanningDemo,
    OODAdaptationDemo,
    FlagshipWorldModelDemo,
)

# Run individual quantitative demos
print(PhysicsPredictionDemo().run())
print(MultimodalUncertaintyDemo().run())
print(HierarchicalPlanningDemo().run())
print(OODAdaptationDemo().run())
print(FlagshipWorldModelDemo().run())

# Render MP4 videos (requires `ffmpeg` on PATH)
PhysicsPredictionDemo().render_video("out_video1.mp4")
```

### CLI
```bash
chjepa demo --video all --fast
chjepa demo --video 2
```

---

## Included Real-World 3D Datasets (`real3d_data/`)

This repository includes the real 3D datasets and compact cached encodings used in our benchmarks:
- **Meta FAIR `IntPhys 2`**: `real3d_data/intphys2_debug/` (`60` clips) + `real3d_data/intphys2_main/` (`72` `Easy/Medium/Hard` clips) — **Zero-Shot `Debug -> Main`: `63.9%` overall (`Easy 75.0%`, `Hard 75.0%`)** vs. `StatelessDINOv2 58.3%` and published `V-JEPA 2 61.3%`.
- **Real Franka Emika Panda (`lerobot/droid_100`)**: `real3d_data/droid_100/` (`32,212` frames, `exterior_1_left.mp4` via Git LFS + state/action parquets) — **`0.0149 m`** 4-step 3D XYZ MAE on unseen kitchens (`vs. 0.0396 m` persistence) and **`0.0161 m`** under 55% partial occlusion.
- **Wikimedia Lab Robot (`UR5e`)**: `real3d_data/internet_videos/lab_robot_crucibles.webm` — **`0.4381`** vs. `0.7075` Stateless DINOv2 (`38.1%` lower latent error behind 62% 3D occlusion).

---

## Documentation & Benchmarks

- Full mathematical formulation, anti-collapse proof, Kernel-CME uncertainty equations, causal subspace details, and complete reproduction scripts are in [`ARCHITECTURE_AND_BENCHMARKS.md`](ARCHITECTURE_AND_BENCHMARKS.md).
- Run the test suite:
  ```bash
  pytest
  ```
- Run full real-world 3D evaluations:
  ```bash
  python real3d/eval_intphys2.py
  python real3d/eval_droid100_and_internet.py
  python real3d/verify_all_7_problems.py
  ```

---

## License

Licensed under the **Apache License 2.0** — see [`LICENSE`](LICENSE).
