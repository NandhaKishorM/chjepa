# chjepa

**An open-source JEPA (Joint-Embedding Predictive Architecture) implementation for physical prediction, multiple future imagination, safe robot planning, and online adaptation without retraining.**

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NandhaKishorM/chjepa/blob/main/notebooks/chjepa_colab_quickstart.ipynb)
[![PyPI](https://img.shields.io/pypi/v/chjepa.svg)](https://pypi.org/project/chjepa/)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/python-3.9%2B-blue.svg)](pyproject.toml)

A Joint-Embedding Predictive Architecture (JEPA), proposed by Yann LeCun, learns about the world by predicting compact internal states rather than painting every pixel of future frames. Standard JEPA models struggle when representations collapse into trivial constants, when uncertain collisions average left and right paths into an obstacle, when background patterns create false shortcuts, and when surface friction or object shapes change. `chjepa` solves these bottlenecks by combining a frozen `dinov2-small` vision reader and a 16 kHz audio encoder with a motion-delta causal state space, 16-particle conditional future sampling, an occlusion belief filter, a two-level risk-aware planner, and instant recursive adaptation with long-term memory.

---

## Install and Quickstart

Run locally or open the T4 GPU quickstart notebook in [Google Colab](https://colab.research.google.com/github/NandhaKishorM/chjepa/blob/main/notebooks/chjepa_colab_quickstart.ipynb):

```bash
pip install chjepa
```

Run a simple world-model future prediction or replicate the benchmarks in 3 lines:

```python
from chjepa import CHJEPADemo

demo = CHJEPADemo(fast=True)
print(demo.run_video2_multimodal())  # Predicts 16 branching futures (100% mode recall)
```

![Benchmark Summary Dashboard](https://raw.githubusercontent.com/NandhaKishorM/chjepa/main/artifacts/ch_jepa_7_problems_dashboard.png)

---

## 7 Open Problems Solved

1. **Multimodal Future Prediction**: Samples 16 coherent particle trajectories from local transition probabilities instead of averaging conflicting paths into a crash (`100.0%` mode recall vs. `30.0%` single-point baseline).
2. **Long-Horizon Prediction**: Keeps rollouts bounded and accurate over 24 to 44 steps without exploding (`0.12` vs. `0.33` persistence on 3D ramps, and `63.9%` zero-shot on Meta IntPhys 2 vs. `61.3%` V-JEPA 2).
3. **Causal Reasoning and Counterfactuals**: Builds state projections from frame-to-frame motion deltas so static background confounders drop into the nullspace (`100.0%` accuracy under adversarial intervention vs. `50.0%` naive classifier).
4. **Learning Unfamiliar Physics**: Detects regime shifts via a surprise monitor and updates physical friction and slosh scaling via recursive least squares in milliseconds with zero retraining (`20.0%` up to `83.3%` on slippery ice, `100.0%` on tall fragile wine glass).
5. **Hierarchical Planning**: Pairs a slow grid pathfinder around visual obstacles with a fast 10-step risk-sensitive lookahead controller (`100.0%` goal success and `0.0%` spills vs. `100.0%` greedy spills).
6. **Continual Learning and Long-Term Memory**: Stores room and container signatures in memory slots and recalls them upon return without forgetting prior skills (`90.0%` to `100.0%` retention after three unseen worlds).
7. **Cross-Modal Real-World Intelligence**: Fuses vision, proprioception, and self-noise-cancelled 16 kHz sound to track hidden bumps behind barriers (`24.5%` lower slosh error), real Franka robots (`1.49 cm` 3D error on unseen kitchens), and a real UR5e laboratory arm (`38.1%` lower occlusion error).

---

## What the 5 Videos Prove

| Video | Title | What It Proves |
|---|---|---|
| **Video 1** | Can AI Predict Physics? | Predicts curved acceleration, obstacle collision, stop point, and counterfactual removal from only 2 frames |
| **Video 2** | AI Can Imagine What Happens Next | Imagines 16 distinct left, right, and rebound branches simultaneously with calibrated probabilities |
| **Video 3** | From Prediction to Action | Plans around obstacles without spilling and keeps tracking while hidden behind a solid 3D wall |
| **Video 4** | AI Learns a World It Has Never Seen | Adapts to icy floors, tall wine glasses, and double obstacles with zero retraining, while remembering prior tables |
| **Video 5** | Full Autonomous Demonstration | Combines unfamiliar glass, slippery floor, obstacle, 3D barrier, audio, and unexpected bump recovery in one run |

---

## Demonstration Videos

### Full 5-in-1 Combined Demonstration (All 5 Experiments, 49s)
Watch all five demonstrations back-to-back in a single video with synchronized 16 kHz audio, or browse the individual videos below:

[![Full 5-Demo Compilation](https://raw.githubusercontent.com/NandhaKishorM/chjepa/main/videos/previews/Full_Compilation.gif)](https://github.com/NandhaKishorM/chjepa/blob/main/videos/CH_JEPA_Full_5_Demo_Compilation.mp4)

> [Watch Full Combined MP4 (`videos/CH_JEPA_Full_5_Demo_Compilation.mp4`)](https://github.com/NandhaKishorM/chjepa/blob/main/videos/CH_JEPA_Full_5_Demo_Compilation.mp4)

---

### Individual Videos

### 1. Can AI Predict Physics?
[![Video 1: Can AI Predict Physics?](https://raw.githubusercontent.com/NandhaKishorM/chjepa/main/videos/previews/Video1.gif)](https://github.com/NandhaKishorM/chjepa/blob/main/videos/Video1_Can_AI_Predict_Physics.mp4)

> [Watch Video 1 MP4](https://github.com/NandhaKishorM/chjepa/blob/main/videos/Video1_Can_AI_Predict_Physics.mp4)

### 2. AI Can Imagine What Happens Next
[![Video 2: AI Can Imagine What Happens Next](https://raw.githubusercontent.com/NandhaKishorM/chjepa/main/videos/previews/Video2.gif)](https://github.com/NandhaKishorM/chjepa/blob/main/videos/Video2_AI_Can_Imagine_What_Happens_Next.mp4)

> [Watch Video 2 MP4](https://github.com/NandhaKishorM/chjepa/blob/main/videos/Video2_AI_Can_Imagine_What_Happens_Next.mp4)

### 3. From Prediction to Action
[![Video 3: From Prediction to Action](https://raw.githubusercontent.com/NandhaKishorM/chjepa/main/videos/previews/Video3.gif)](https://github.com/NandhaKishorM/chjepa/blob/main/videos/Video3_From_Prediction_to_Action.mp4)

> [Watch Video 3 MP4](https://github.com/NandhaKishorM/chjepa/blob/main/videos/Video3_From_Prediction_to_Action.mp4)

### 4. AI Learns a World It Has Never Seen
[![Video 4: AI Learns a World It Has Never Seen](https://raw.githubusercontent.com/NandhaKishorM/chjepa/main/videos/previews/Video4.gif)](https://github.com/NandhaKishorM/chjepa/blob/main/videos/Video4_AI_Learns_a_World_It_Has_Never_Seen.mp4)

> [Watch Video 4 MP4](https://github.com/NandhaKishorM/chjepa/blob/main/videos/Video4_AI_Learns_a_World_It_Has_Never_Seen.mp4)

### 5. Full Autonomous Demonstration
[![Video 5: Full Autonomous Demonstration](https://raw.githubusercontent.com/NandhaKishorM/chjepa/main/videos/previews/Video5.gif)](https://github.com/NandhaKishorM/chjepa/blob/main/videos/Video5_I_Solved_JEPA_Full_Demonstration.mp4)

> [Watch Video 5 MP4](https://github.com/NandhaKishorM/chjepa/blob/main/videos/Video5_I_Solved_JEPA_Full_Demonstration.mp4)

---

## Replication Code

Replicate all five quantitative demonstrations or export fresh MP4 videos in Python or from the command line:

```python
from chjepa import (
    CHJEPADemo,
    PhysicsPredictionDemo,
    MultimodalUncertaintyDemo,
    HierarchicalPlanningDemo,
    OODAdaptationDemo,
    FlagshipWorldModelDemo,
)

# Replicate all 5 experiments at once
all_results = CHJEPADemo().run_all()

# Or replicate any single video & render its MP4 (requires ffmpeg)
print(PhysicsPredictionDemo().run())
PhysicsPredictionDemo().render_video("my_video1.mp4")
```

```bash
# Command line replication
chjepa demo --video all --fast

# Full repo evaluation scripts (including real 3D datasets)
pytest
python real3d/eval_intphys2.py
python real3d/eval_droid100_and_internet.py
python real3d/verify_all_7_problems.py
```

---

## Practical Use Cases (With Your Own Data)

`chjepa` works directly on your own `.mp4`/`.webm`/`.mov` videos, image frame folders, `.wav` sound files, `.csv` trajectory logs, or live sensors.

### 1. Predict Multiple Futures or Test Counterfactual Actions on Your Own Data
```python
from chjepa import JEPAWorldModel
import numpy as np

# Fit directly on custom user video files and optional WAV audio
wm = JEPAWorldModel(latent_dim=24, n_particles=16).fit_videos(
    ["./my_clips/run1.mp4", "./my_clips/run2.mp4"],
    audio_paths=["./my_clips/run1.wav", "./my_clips/run2.wav"],
)
z0 = wm.encode("./my_clips/test_clip.mp4")[1]
futures, branch_probs = wm.rollout_multimodal(z0, steps=12)

# Or fit directly on a CSV sensor/trajectory log
wm_csv = JEPAWorldModel(latent_dim=8).fit_csv(
    ["./robot_log.csv"],
    state_cols=["x", "y", "vx", "vy"],
    action_cols=["ax", "ay"],
)
cf = wm_csv.counterfactual(
    z0=wm_csv.encode(np.array([[0.1, 0.5, 0.0, 0.0]]))[0],
    do_actions_a=np.ones((8, 2)),
    do_actions_b=-np.ones((8, 2)),
)
```

### 2. Score Unexpected Physical Events or Anomalies in Your Own Videos
```python
from chjepa import VideoPhysicsScorer

scorer = VideoPhysicsScorer(fps=4).fit_normal_videos([
    "./normal/clip_01.mp4",
    "./normal/clip_02.mp4",
])
result = scorer.score_video("./incoming/camera_feed.mp4")
print(result["surprise_score"], result["estimated_visibility"])
```

### 3. Drop-In Risk-Aware Control and Memory for Custom Environments
```python
from chjepa import ContinualWorldAgent
import numpy as np

action_vectors = np.array([[-0.5, 0.0], [0.0, 0.0], [0.5, 0.0]])
agent = ContinualWorldAgent(state_dim=4, n_actions=3, action_vectors=action_vectors)
agent.fit_offline(user_transitions)  # list of (state_t, action_idx, state_next)

act = agent.select_action(
    current_state,
    reward_fn=lambda s, a: -np.linalg.norm(s[:2] - goal_xy),
    risk_fn=lambda s: abs(s[2]) > 0.35,
)
agent.observe(current_state, act, next_state)
agent.save_regime(room_signature, label="warehouse_floor")
```

```bash
# Run directly on user video directories from terminal
chjepa score-video --train-dir ./normal_clips --test-video ./test.mp4
chjepa predict-video --train-dir ./clips --input-video ./clip.mp4 --steps 12
```

---

## Included Real-World 3D Datasets (`real3d_data/`)

- **IntPhys 2**: `real3d_data/intphys2_debug/` (60 clips) and `real3d_data/intphys2_main/` (72 Easy, Medium, and Hard clips) -> `63.9%` zero-shot overall (`75.0%` Easy, `75.0%` Hard) vs. `58.3%` stateless baseline and `61.3%` V-JEPA 2.
- **DROID-100 Franka Robot**: `real3d_data/droid_100/` (32,212 real robot frames via Git LFS) -> `0.0149 m` 4-step 3D error on unseen kitchens (vs. `0.0396 m` persistence) and `0.0161 m` behind 55% visual occlusion.
- **Lab Robot Arm (UR5e)**: `real3d_data/internet_videos/lab_robot_crucibles.webm` -> `38.1%` lower latent tracking error behind 62% occlusion (`0.4381` vs. `0.7075`).

---

## Hardware and Runtime Environment

Every benchmark, 3D video encoding run, and closed-loop planning test was executed locally on a consumer laptop with zero cloud GPU clusters:

- **Machine**: MacBook Air (`Mac17,3`), Apple M5 chip (10-core CPU: 4 Super + 6 Efficiency), 16 GB unified memory
- **OS & Acceleration**: macOS 26.5.2, PyTorch 2.14.0 with Apple Metal Performance Shaders (MPS) for `dinov2-small` inference + CPU NumPy for planning and online recursive updates
- **Software**: Python 3.11.16, `transformers` 5.17.0, `numpy` 2.4.6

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
