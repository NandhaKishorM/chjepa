# chjepa

**An open-source visual and audio world model that predicts physical motion, imagines multiple possible futures, plans robot actions safely, and adapts to unfamiliar environments without retraining.**

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/python-3.9%2B-blue.svg)](pyproject.toml)

### How It Works

Most world models try to predict one single average future directly from raw pixels. That causes three well-known failures: internal representations collapse into trivial constants, uncertain collisions blur into an impossible middle path, and any change to surface friction or container shape breaks the controller.

`chjepa` fixes these bottlenecks by separating **perception** (reading the world) from **physics prediction, risk-aware planning, and fast online adaptation**:

1. **Stable visual and audio perception**: A frozen vision backbone (`dinov2-small`, 224x224 pixels) extracts spatial grid tokens. Subtracting the median table background removes lighting and color changes while preserving object positions and motion. A 16 kHz audio encoder hears rolling speed, impacts, and water sloshing.
2. **Focusing only on things actions actually change**: Instead of memorizing static background details (such as a colored lamp on a wall), the model builds its state space from frame-to-frame motion and action effects. Background distractions fall out automatically.
3. **Imagining multiple futures instead of one average**: When a rolling ball hits the edge of a peg, it can bounce left, bounce right, or stop. Rather than averaging left and right into a straight crash, the predictor samples 16 distinct particle paths from nearby physical transitions and estimates calibrated probabilities for each outcome.
4. **Remembering hidden objects behind obstacles**: When a glass moves behind an opaque barrier, visual patch motion drops. An occlusion belief filter pauses visual updates and keeps tracking position and tilt using learned motion physics and sound until the object reappears.
5. **Two-level planning and instant adaptation without retraining**: A high-level grid planner finds safe waypoints around obstacles, while a low-level lookahead controller steers smoothly and protects against worst-case spills. When surface slipperiness or glass shape changes, a lightweight surprise monitor detects the shift and updates physical friction and slosh parameters in milliseconds with zero neural network gradient updates, saving each learned setting in memory for future reuse.

![Benchmark Summary Dashboard](https://raw.githubusercontent.com/NandhaKishorM/chjepa/main/artifacts/ch_jepa_7_problems_dashboard.png)

---

## Demonstration Videos

Click any animated preview below to open the full 1280x720 video with synchronized sound:

### 1. Can AI Predict Physics? (Long-Horizon Trajectory Prediction)
From only the first two video frames, the model predicts the full 24-step curved ramp acceleration, obstacle collision, stopping point, and what would happen if the obstacle were removed (`0.1205` final error vs. `0.3275` for staying still).

[![Video 1: Can AI Predict Physics?](https://raw.githubusercontent.com/NandhaKishorM/chjepa/main/videos/previews/Video1.gif)](https://github.com/NandhaKishorM/chjepa/blob/main/videos/Video1_Can_AI_Predict_Physics.mp4)

> [Watch Video 1 MP4](https://github.com/NandhaKishorM/chjepa/blob/main/videos/Video1_Can_AI_Predict_Physics.mp4)

---

### 2. AI Can Imagine What Happens Next (Multiple Possible Futures)
When a ball rolls straight toward a round peg, tiny surface variations decide whether it deflects left, deflects right, or bounces back. A standard single-trajectory model catches only `30.0%` of outcomes, whereas `chjepa` predicts all plausible branches (`100.0%` mode recall).

[![Video 2: AI Can Imagine What Happens Next](https://raw.githubusercontent.com/NandhaKishorM/chjepa/main/videos/previews/Video2.gif)](https://github.com/NandhaKishorM/chjepa/blob/main/videos/Video2_AI_Can_Imagine_What_Happens_Next.mp4)

> [Watch Video 2 MP4](https://github.com/NandhaKishorM/chjepa/blob/main/videos/Video2_AI_Can_Imagine_What_Happens_Next.mp4)

---

### 3. From Prediction to Action (Robot Planning and Hidden Objects)
A robot arm carries a water-filled glass around obstacles to a target pad without spilling (`100.0%` goal success, `0.0%` spills vs. `100.0%` spills for a short-sighted controller), and keeps tracking cleanly even while hidden behind a solid barrier.

[![Video 3: From Prediction to Action](https://raw.githubusercontent.com/NandhaKishorM/chjepa/main/videos/previews/Video3.gif)](https://github.com/NandhaKishorM/chjepa/blob/main/videos/Video3_From_Prediction_to_Action.mp4)

> [Watch Video 3 MP4](https://github.com/NandhaKishorM/chjepa/blob/main/videos/Video3_From_Prediction_to_Action.mp4)

---

### 4. AI Learns a World It Has Never Seen (Adapting Without Retraining)
Trained only on a ceramic mug over a wooden table, the controller adapts live with zero retraining when moved onto a slippery icy surface (`20.0%` up to `83.3%` goal success), a fragile tall wine glass (`100.0%` success, `0.0%` spills), and a wide bowl with double obstacles (`83.3%` to `100.0%` success), then recalls the original table from memory (`90.0%` to `100.0%` retention).

[![Video 4: AI Learns a World It Has Never Seen](https://raw.githubusercontent.com/NandhaKishorM/chjepa/main/videos/previews/Video4.gif)](https://github.com/NandhaKishorM/chjepa/blob/main/videos/Video4_AI_Learns_a_World_It_Has_Never_Seen.mp4)

> [Watch Video 4 MP4](https://github.com/NandhaKishorM/chjepa/blob/main/videos/Video4_AI_Learns_a_World_It_Has_Never_Seen.mp4)

---

### 5. Full Autonomous Demonstration
Combining everything in one run: an unfamiliar fragile tall glass on a slippery floor, navigating around an obstacle, passing behind a solid barrier, listening to live audio while recovering from an unexpected physical bump mid-way, and landing safely on the goal pad.

[![Video 5: Full Autonomous Demonstration](https://raw.githubusercontent.com/NandhaKishorM/chjepa/main/videos/previews/Video5.gif)](https://github.com/NandhaKishorM/chjepa/blob/main/videos/Video5_I_Solved_JEPA_Full_Demonstration.mp4)

> [Watch Video 5 MP4](https://github.com/NandhaKishorM/chjepa/blob/main/videos/Video5_I_Solved_JEPA_Full_Demonstration.mp4)

---

## Quickstart

### Install
```bash
pip install chjepa
```

### Replicate All 5 Demonstrations in 2 Lines
```python
from chjepa import CHJEPADemo

results = CHJEPADemo().run_all()
print(results)
```

### Replicate Any Single Demonstration (or Export Videos)
```python
from chjepa import (
    PhysicsPredictionDemo,
    MultimodalUncertaintyDemo,
    HierarchicalPlanningDemo,
    OODAdaptationDemo,
    FlagshipWorldModelDemo,
)

# Quantitative evaluation for each capability
print(PhysicsPredictionDemo().run())
print(MultimodalUncertaintyDemo().run())
print(HierarchicalPlanningDemo().run())
print(OODAdaptationDemo().run())
print(FlagshipWorldModelDemo().run())

# Export any demonstration as an MP4 video (requires ffmpeg on PATH)
PhysicsPredictionDemo().render_video("video1_physics.mp4")
```

### Command Line
```bash
chjepa demo --video all --fast
chjepa demo --video 2
```

---

## Included Real-World 3D Datasets (`real3d_data/`)

The repository includes the real video datasets and feature caches used for evaluation:
- **IntPhys 2**: `real3d_data/intphys2_debug/` (60 clips) and `real3d_data/intphys2_main/` (72 Easy, Medium, and Hard clips). Zero-shot transfer reaches `63.9%` overall (`75.0%` Easy, `75.0%` Hard) vs. `58.3%` for a stateless vision baseline and `61.3%` published for Meta V-JEPA 2.
- **DROID-100 Franka Robot**: `real3d_data/droid_100/` (32,212 real robot frames, video stored via Git LFS). Achieves `0.0149 m` 4-step 3D end-effector error on unseen kitchens (vs. `0.0396 m` persistence) and `0.0161 m` behind 55% visual occlusion.
- **Lab Robot Arm (UR5e)**: `real3d_data/internet_videos/lab_robot_crucibles.webm`. Cuts latent tracking error behind 62% occlusion by `38.1%` (`0.4381` vs. `0.7075`).

---

## Reproducing Benchmarks and Tests

Full mathematical derivations and benchmark tables are in [`ARCHITECTURE_AND_BENCHMARKS.md`](ARCHITECTURE_AND_BENCHMARKS.md).

```bash
pytest
python real3d/eval_intphys2.py
python real3d/eval_droid100_and_internet.py
python real3d/verify_all_7_problems.py
```

---

## License

Licensed under the **Apache License 2.0**. See [`LICENSE`](LICENSE).
