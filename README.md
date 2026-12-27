# chjepa

**An open-source JEPA (Joint-Embedding Predictive Architecture) implementation built for physical prediction, multimodal future imagination, safe robot planning, and online adaptation without retraining.**

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/python-3.9%2B-blue.svg)](pyproject.toml)

### How It Works

This JEPA implementation follows Yann LeCun's core principle: instead of predicting raw pixels frame by frame, encode observations into an abstract state space and predict how states evolve under actions. Standard JEPA models often suffer from representation collapse, single-point mean averaging across branching futures, spurious background shortcuts, and failure when physical friction changes.

`chjepa` solves these bottlenecks by combining **frozen high-resolution perception** with **causal motion projection, multimodal particle rollouts, risk-aware planning, and fast online adaptation**:

1. **Stable visual and audio perception**: A frozen vision backbone (`dinov2-small`, 224x224 pixels) produces spatial grid tokens. Subtracting the median table background cancels lighting and floor color shifts while preserving object positions and motion. A 16 kHz audio encoder hears rolling speed, impacts, and water sloshing.
2. **Focusing only on things actions actually change**: Instead of memorizing static background details (such as a colored lamp on a wall), the model builds its state space from frame-to-frame motion and action effects. Background distractions fall out automatically.
3. **Imagining multiple futures instead of one average**: When a rolling ball hits the edge of a peg, it can bounce left, bounce right, or stop. Rather than averaging left and right into a straight crash, the predictor samples 16 distinct particle paths from nearby physical transitions and estimates calibrated probabilities for each outcome.
4. **Remembering hidden objects behind obstacles**: When a glass moves behind an opaque barrier, visual patch motion drops. An occlusion belief filter pauses visual updates and keeps tracking position and tilt using learned motion physics and sound until the object reappears.
5. **Two-level planning and instant adaptation without retraining**: A high-level grid planner finds safe waypoints around obstacles, while a low-level lookahead controller steers smoothly and protects against worst-case spills. When surface slipperiness or glass shape changes, a lightweight surprise monitor detects the shift and updates physical friction and slosh parameters in milliseconds with zero neural network gradient updates, saving each learned setting in memory for future reuse.

![Benchmark Summary Dashboard](https://raw.githubusercontent.com/NandhaKishorM/chjepa/main/artifacts/ch_jepa_7_problems_dashboard.png)

---

## Practical Use Cases (With Your Own Data)

`chjepa` is built for real user inputs: custom `.mp4`/`.webm`/`.mov` videos, folders of image frames, `.wav` audio files, `.csv` trajectory logs, or live sensor arrays.

### 1. Predict Multiple Futures or Run Counterfactuals on Your Own Data
```python
from chjepa import JEPAWorldModel
import numpy as np

# Option A: Fit directly on your own video files (and optional WAV audio)
wm = JEPAWorldModel(latent_dim=24, n_particles=16).fit_videos(
    ["./my_clips/run1.mp4", "./my_clips/run2.mp4"],
    audio_paths=["./my_clips/run1.wav", "./my_clips/run2.wav"],
)
z0 = wm.encode("./my_clips/test_clip.mp4")[1]
futures, branch_probs = wm.rollout_multimodal(z0, steps=12)

# Option B: Fit directly on a user CSV trajectory log
wm_csv = JEPAWorldModel(latent_dim=8).fit_csv(
    ["./robot_log.csv"],
    state_cols=["x", "y", "vx", "vy"],
    action_cols=["ax", "ay"],
)
cf = wm_csv.counterfactual(z0=wm_csv.encode(np.array([[0.1, 0.5, 0.0, 0.0]]))[0],
                         do_actions_a=np.ones((8, 2)),
                         do_actions_b=-np.ones((8, 2)))
```

### 2. Score Physics Violations or Unexpected Anomalies in Custom Videos
```python
from chjepa import VideoPhysicsScorer

scorer = VideoPhysicsScorer(fps=4).fit_normal_videos([
    "./normal/clip_01.mp4",
    "./normal/clip_02.mp4",
])
result = scorer.score_video("./incoming/camera_feed.mp4")
print(result["surprise_score"], result["estimated_visibility"])
```

### 3. Drop-In Continual Control with Risk Protection and Memory
```python
from chjepa import ContinualWorldAgent
import numpy as np

action_vectors = np.array([[-0.5, 0.0], [0.0, 0.0], [0.5, 0.0]])
agent = ContinualWorldAgent(state_dim=4, n_actions=3, action_vectors=action_vectors)
agent.fit_offline(user_transitions)  # list of (state_t, action_idx, state_next)

# Choose safe actions with your own reward & risk function
act = agent.select_action(
    current_state,
    reward_fn=lambda s, a: -np.linalg.norm(s[:2] - goal_xy),
    risk_fn=lambda s: abs(s[2]) > 0.35,
)
# Adapt online with zero retraining when your environment changes
agent.observe(current_state, act, next_state)
agent.save_regime(room_signature, label="warehouse_floor")
```

### Command Line (User Videos & Reproducible Demos)
```bash
chjepa score-video --train-dir ./normal_clips --test-video ./test.mp4
chjepa predict-video --train-dir ./clips --input-video ./clip.mp4 --steps 12
chjepa demo --video all --fast
```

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

## Replicating All 5 Benchmarks

```bash
pip install chjepa
```

```python
from chjepa import CHJEPADemo

results = CHJEPADemo().run_all()
print(results)
```

Or run any single experiment:
```python
from chjepa import (
    PhysicsPredictionDemo,
    MultimodalUncertaintyDemo,
    HierarchicalPlanningDemo,
    OODAdaptationDemo,
    FlagshipWorldModelDemo,
)

print(PhysicsPredictionDemo().run())
PhysicsPredictionDemo().render_video("video1_physics.mp4")
```

---

## Included Real-World 3D Datasets (`real3d_data/`)

The repository includes the real video datasets and feature caches used for evaluation:
- **IntPhys 2**: `real3d_data/intphys2_debug/` (60 clips) and `real3d_data/intphys2_main/` (72 Easy, Medium, and Hard clips). Zero-shot transfer reaches `63.9%` overall (`75.0%` Easy, `75.0%` Hard) vs. `58.3%` for a stateless vision baseline and `61.3%` published for Meta V-JEPA 2.
- **DROID-100 Franka Robot**: `real3d_data/droid_100/` (32,212 real robot frames, video stored via Git LFS). Achieves `0.0149 m` 4-step 3D end-effector error on unseen kitchens (vs. `0.0396 m` persistence) and `0.0161 m` behind 55% visual occlusion.
- **Lab Robot Arm (UR5e)**: `real3d_data/internet_videos/lab_robot_crucibles.webm`. Cuts latent tracking error behind 62% occlusion by `38.1%` (`0.4381` vs. `0.7075`).

---

## References and Citations

1. Yann LeCun (2022). *A Path Towards Autonomous Machine Intelligence*. Version 0.9.2 (June 2022), [OpenReview](https://openreview.net/forum?id=BZ5a1r-kVsf).
2. Mahmoud Assran, Quentin Duval, Ishan Misra, Piotr Bojanowski, Pascal Vincent, Michael Rabbat, Yann LeCun, Nicolas Ballas (2023). *Self-Supervised Learning from Images with a Joint-Embedding Predictive Architecture*. Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR 2023), pp. 15619-15629. [arXiv:2301.08243](https://arxiv.org/abs/2301.08243).
3. Adrien Bardes, Jean Ponce, Yann LeCun (2022). *VICReg: Variance-Invariance-Covariance Regularization for Self-Supervised Learning*. International Conference on Learning Representations (ICLR 2022). [arXiv:2105.04906](https://arxiv.org/abs/2105.04906).
4. Maxime Oquab, Timothee Darcet, Theo Moutakanni, Huy Vo, Marc Szafraniec, Vasil Khalidov, Pierre Fernandez, Daniel Haziza, Francisco Massa, Alaaeldin El-Nouby, et al. (2024). *DINOv2: Learning Robust Visual Features without Supervision*. Transactions on Machine Learning Research (TMLR 2024). [arXiv:2304.07193](https://arxiv.org/abs/2304.07193).
5. Mahmoud Assran, Adrien Bardes, David Fan, Quentin Garrido, Russell Howes, Mojtaba Komeili, Matthew Muckley, Ammar Rizvi, Claire Roberts, Koustuv Sinha, et al. (2025). *V-JEPA 2: Self-Supervised Video Models Enable Understanding, Prediction and Planning*. [arXiv:2506.09985](https://arxiv.org/abs/2506.09985).
6. Florian Bordes, Quentin Garrido, Justine T. Kao, Adina Williams, Michael Rabbat, Emmanuel Dupoux (2025). *IntPhys 2: Benchmarking Intuitive Physics Understanding in Complex Synthetic Environments*. [arXiv:2506.09849](https://arxiv.org/abs/2506.09849).
7. Alexander Khazatsky, Karl Pertsch, Suraj Nair, Ashwin Balakrishna, Sudeep Dasari, Siddharth Karamcheti, Soroush Nasiriany, Mohan Kumar Srirama, Lawrence Yunliang Chen, Kirsty Ellis, et al. (2024). *DROID: A Large-Scale In-The-Wild Robot Manipulation Dataset*. [arXiv:2403.12945](https://arxiv.org/abs/2403.12945).
8. Yonathan Efroni, Dipendra Misra, Akshay Krishnamurthy, Alekh Agarwal, John Langford (2022). *Provable RL with Exogenous Distractors via Multistep Inverse Dynamics*. International Conference on Learning Representations (ICLR 2022). [arXiv:2110.08847](https://arxiv.org/abs/2110.08847).
9. Le Song, Jonathan Huang, Alex Smola, Kenji Fukumizu (2009). *Hilbert Space Embeddings of Conditional Distributions with Applications to Dynamical Systems*. Proceedings of the 26th International Conference on Machine Learning (ICML 2009), pp. 961-968. [DOI: 10.1145/1553374.1553497](https://doi.org/10.1145/1553374.1553497).
10. R. Tyrrell Rockafellar, Stanislav Uryasev (2000). *Optimization of Conditional Value-at-Risk*. Journal of Risk, 2(3), pp. 21-41. [DOI: 10.21314/JOR.2000.038](https://doi.org/10.21314/JOR.2000.038).
11. E. S. Page (1954). *Continuous Inspection Schemes*. Biometrika, 41(1-2), pp. 100-115. [DOI: 10.1093/biomet/41.1-2.100](https://doi.org/10.1093/biomet/41.1-2.100).

---

## License

Licensed under the **Apache License 2.0**. See [`LICENSE`](LICENSE).
