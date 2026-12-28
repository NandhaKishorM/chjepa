# chjepa

**An open-source JEPA (Joint-Embedding Predictive Architecture) implementation with zero pretrained vision weights (`0% DINOv2`, `0% ImageNet`, `0% transformers`) for physical trajectory prediction, multimodal future imagination, causal invariance, multi-stage robotic planning, and online adaptation without retraining.**

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NandhaKishorM/chjepa/blob/main/notebooks/chjepa_colab_quickstart.ipynb)
[![PyPI](https://img.shields.io/pypi/v/chjepa.svg)](https://pypi.org/project/chjepa/)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/python-3.9%2B-blue.svg)](pyproject.toml)

A Joint-Embedding Predictive Architecture (JEPA), proposed by Yann LeCun, learns about the world by predicting compact internal states rather than painting every pixel of future frames. Version `0.2.0` of `chjepa` removes all pretrained vision backbones (`0% DINOv2`, `0% ImageNet`, `0% transformers`), all 3D camera calibration matrices (`0% _project_3d`) in agents and planners, all tabletop RGB color rules, all digitally pasted occlusion boxes, and all test-time ground-truth state leakage.

### Transparency: Learned Neural Networks vs. Classical Signal/Image Features
To keep the claims completely accurate, `chjepa` combines **random-init neural networks trained from scratch** with **classical (non-learned) signal and image-processing descriptors** depending on the task:
- **Learned from scratch (random-init `Conv2d`/MLPs):** `ScratchWorldModel` (48x48 spatial keypoint ConvNet + 36x36 foveated slosh ConvNet + latent predictors/hazard/audio/edge heads, using RGB alongside fixed Sobel/coordinate channels), `NeuralMDNRampJEPA` (3-mode GMM dynamics MLP), `SharpScratchPendulumEncoder` (`Pendulum-v1` 96x96 keypoint ConvNet), `ScratchIntPhysJEPA` (`53.1%` / `54.2%` on synthetic IntPhys 2), and `BilinearMetric` (`IntPhys 2`).
- **Hand-designed classical features + linear/EWRLS models (no learned ConvNet weights in the encoder):** `ScratchVideoMotionEncoder` (Sobel edges + 17x17 local avg + 6x6 pooling + motion centroids for DROID-100, UR5e, and `VideoPhysicsScorer`), 2D block-matching stabilization + Sobel/chroma/gap cues in `eval_intphys2_fps8.py` (`68.8%` / `71.9%`), median-centroid extraction before `NeuralMDNRampJEPA`, hardcoded pixel-row bands for `CartPole-v1`, 16 kHz FFT `AudioSpecEncoder`, and 2D anomaly parsing + A* waypoints.

---

## Install and Quickstart

Run locally or open the T4 GPU quickstart notebook in [Google Colab](https://colab.research.google.com/github/NandhaKishorM/chjepa/blob/main/notebooks/chjepa_colab_quickstart.ipynb):

```bash
pip install chjepa
```

Run a simple world-model future prediction or replicate the benchmarks in 3 lines (zero pretrained model downloads):

```python
from chjepa import CHJEPADemo

demo = CHJEPADemo(fast=True)
print(demo.run_video2_multimodal())  # O(1) Neural MDN predicts all branching futures
```

![Benchmark Summary Dashboard](https://raw.githubusercontent.com/NandhaKishorM/chjepa/main/artifacts/ch_jepa_7_problems_dashboard.png)

---

## Verified Benchmark Results (`v0.2.0`, Zero Pretrained Weights)

1. **Synthetic 3D Tabletop (`ScratchWorldModel` ConvNets + H9/H10):** End-to-end random-init encoder trained with hue permutations (`Effective Rank = 16.07/34`, probe `R^2(gx, gy) = [0.986, 0.926]`) reaches `100.0%` goal / `0.0%` spill on Standard 3D Table, `100.0%` on Unseen RGB Channel-Permuted Tables (`0%` color rules), `90.0%` behind 3D Occlusion Barriers (`0%` spill), `100.0% -> 83.3%` on Tall Wine Glass (`0%` spill), `100.0% -> 83.3%` on 1.65x Icy Floors, and `90.0%` skill retention.
2. **O(1) Multimodal Future Prediction (`NeuralMDNRampJEPA`):** Replaces `O(N)` k-NN lookup with a 3-mode Gaussian Mixture Network over spatial centroid/motion/audio features (`100.0%` mode recall vs. `30.0%` deterministic MSE collapse, `0.0858` 24-step error vs. `0.3274` persistence, `0.0852` Brier calibration, and `6.87 ms` constant rollout latency vs. `244.76 ms` k-NN at `N=200k`).
3. **Causal Invariance and Counterfactuals:** Adversarial intervention `do(lamp)` under 92% spurious wall correlation scores `100.0%` vs. `0.0%` naive pixel classifier (`0.0715` `do(no_obs)` counterfactual error).
4. **3-Level 180-Step Hierarchical Planning:** Macro stage sequencer + image-space elliptical A* + 10-step CVaR MPC achieves `100.0%` full 4-stage completion (`4.00/4` stages, `0.0%` spill) across double obstacles, a 3D wall, and an unexpected `t=70` bump, vs. `0.0%` (`0.00/4` stages) for flat 1-level MPC.
5. **Synthetic 3D Video (`fps=8`, 156 Clips on Meta IntPhys 2, Unreal/Blender):** Pure learned `ScratchIntPhysJEPA` ConvNet reaches `53.1%` zero-shot / `54.2%` LOSO; pairing `fps=8` block-matching camera stabilization + hand-designed Sobel/chroma/gap cues + `BilinearMetric` + H9-CME reaches `68.8%` zero-shot (`77.5%` moving cameras) and `71.9%` Leave-One-Scene-Out (`80.0%` moving cameras, `75.0%` Medium, `69.4%` Hard) across 96 paired clips (`156` unique videos), with zero DINOv2 weights.
6. **Real-World Robotics Video (`DROID-100` Franka & `UR5e` Lab Arm):** Using classical Sobel/salience/motion pooling + linear SVD/Ridge/EWRLS (`ScratchVideoMotionEncoder`), tracking achieves `0.0149 m` 4-step 3D MAE on unseen DROID-100 kitchens (`0.0174 m` vs. `0.0421 m` under camera stream dropout) and `0.1316` vs. `0.9459` under 5-frame UR5e camera blackout (`7.2x` error reduction) with zero pasted occlusion boxes.
7. **External Farama Gymnasium (Pure Pixels, Zero GT State):** `Pendulum-v1` (learned `SharpScratchPendulumEncoder` ConvNet + circle-fit + Value Iteration + EWRLS) reaches `R^2 = [0.999, 0.999, 0.949]` and `-133.6` return (improving OOD `g=14.5, m=1.35` from `-831.4` static to `-474.5`); `CartPole-v1` (row-band pixel tracking + DARE + EWRLS) reaches `200.0/200.0` steps (improving OOD `g=22` from `127.2` static to `149.5`).

---

## What the 6 Videos Show

| Video | Title | What It Shows |
|---|---|---|
| **Video 1** | Can AI Predict Physics? | O(1) Neural MDN predicts curved acceleration, obstacle collision, and counterfactual `do(no_obs)` from 2 frames (`0.0858` err) |
| **Video 2** | AI Can Imagine What Happens Next | Predicts all left, right, and rebound futures at once (`100.0%` recall, `6.87 ms` O(1) vs `244.76 ms` k-NN) |
| **Video 3** | From Prediction to Action | Image-space keypoint ConvNet + A* + CVaR MPC navigates obstacles & tracks behind a 3D wall (`0%` DINOv2, `0%` `_project_3d`) |
| **Video 4** | AI Learns a World It Has Never Seen | Adapts zero-backprop via CUSUM + EWRLS to 1.65x ice, tall glass, unseen RGB permutations, and double obstacles |
| **Video 5** | Full Autonomous Demonstration | Integrated tall glass + slippery floor + 3D wall + `t=10` bump recovery + live 16 kHz audio & benchmark summary |
| **Video 6** | 180-Step Multi-Stage & External Proof | 3-level 4-stage `180`-step tabletop mission (`100%` completion) + synthetic IntPhys 2 + real DROID-100/UR5e + Gymnasium |

---

## Demonstration Videos

### Full 6-in-1 Combined Demonstration (All Experiments, 16 kHz Audio)
Watch all six demonstrations back-to-back in a single video with synchronized 16 kHz audio, or browse the individual videos below:

[![Full 6-Demo Compilation](https://raw.githubusercontent.com/NandhaKishorM/chjepa/main/videos/previews/Full_Compilation.gif)](https://github.com/NandhaKishorM/chjepa/blob/main/videos/CH_JEPA_Full_5_Demo_Compilation.mp4)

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

### 6. 180-Step Multi-Stage Planning & External Physics Validation
[![Video 6: Multi-Stage and External Validation](https://raw.githubusercontent.com/NandhaKishorM/chjepa/main/videos/previews/Video6.gif)](https://github.com/NandhaKishorM/chjepa/blob/main/videos/Video6_MultiStage_And_External_Validation.mp4)

> [Watch Video 6 MP4](https://github.com/NandhaKishorM/chjepa/blob/main/videos/Video6_MultiStage_And_External_Validation.mp4)

---

## Replication Code

Replicate all demonstrations, benchmarks, and external validations in Python or from the terminal:

```python
from chjepa import (
    CHJEPADemo,
    PhysicsPredictionDemo,
    MultimodalUncertaintyDemo,
    HierarchicalPlanningDemo,
    OODAdaptationDemo,
    FlagshipWorldModelDemo,
)

# Replicate all 5 core demonstrations with zero pretrained weights
all_results = CHJEPADemo(fast=True).run_all(fast=True)

# Or replicate any single demonstration & export its MP4 (requires ffmpeg)
print(PhysicsPredictionDemo(fast=True).run())
PhysicsPredictionDemo(fast=True).render_video("my_video1.mp4")
```

```bash
# Command line replication
chjepa demo --video all --fast

# Test suite & benchmark scripts
pytest
python real3d/scratch_jepa.py --eval-only
python real3d/eval_multimodal_and_3level.py
python real3d/train_intphys2_scratch.py
python real3d/eval_intphys2_fps8.py
python real3d/eval_droid100_and_internet.py
uv run --with "gymnasium[classic-control]" --with torch --with numpy --with pillow python real3d/eval_external_gym.py
```

---

## Practical Use Cases (With Your Own Data)

`chjepa` works directly on your own `.mp4`/`.webm`/`.mov` videos, image frame folders, `.wav` sound files, `.csv` trajectory logs, or live sensors without downloading any external weights.

### 1. Predict Multiple Futures or Test Counterfactual Actions on Your Own Data
```python
from chjepa import JEPAWorldModel
import numpy as np

# Fit directly on custom user video files and optional WAV audio (zero pretrained weights)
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

## Included Real-World & Synthetic 3D Datasets (`real3d_data/`)

- **IntPhys 2 (3D Synthetic Unreal/Blender Physics, `fps=8`, 156 clips)**: `real3d_data/intphys2_debug/` (60 clips) and `real3d_data/intphys2_main/` (96 paired / 156 unique Easy, Medium, and Hard clips) -> `53.1%` / `54.2%` with pure ConvNet (`ScratchIntPhysJEPA`), and `68.8%` zero-shot (`77.5%` moving cameras) / `71.9%` LOSO (`80.0%` moving cameras) with camera-stabilized classical cues + `BilinearMetric`.
- **DROID-100 Franka Robot (Real-World Camera Video)**: `real3d_data/droid_100/` (unseen kitchens `70..81`) -> `0.0149 m` 4-step 3D MAE (`0.0174 m` vs. `0.0421 m` under real stream dropout, zero pasted boxes).
- **Lab Robot Arm UR5e (Real-World Camera Video)**: `real3d_data/internet_videos/lab_robot_crucibles.webm` -> `0.1316` vs. `0.9459` stateless under 5-frame blackout (`7.2x` error reduction).

---

## Hardware and Runtime Environment

Every benchmark, training run, video encoding run, and closed-loop planning test was executed locally on a consumer laptop with zero cloud GPU clusters:

- **Machine**: MacBook Air (`Mac17,3`), Apple M5 chip (10-core CPU: 4 Super + 6 Efficiency), 16 GB unified memory
- **OS & Acceleration**: macOS 26.5.2, PyTorch 2.14.0 with Apple Metal Performance Shaders (MPS) + CPU NumPy for planning and online recursive updates
- **Software**: Python 3.11.16, `numpy` 2.4.6, `pillow`

---

## References and Citations

1. Yann LeCun (2022). *A Path Towards Autonomous Machine Intelligence*. Version 0.9.2 (June 2022), [OpenReview](https://openreview.net/forum?id=BZ5a1r-kVsf).
2. Mahmoud Assran, Quentin Duval, Ishan Misra, Piotr Bojanowski, Pascal Vincent, Michael Rabbat, Yann LeCun, Nicolas Ballas (2023). *Self-Supervised Learning from Images with a Joint-Embedding Predictive Architecture*. Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR 2023), pp. 15619-15629. [arXiv:2301.08243](https://arxiv.org/abs/2301.08243).
3. Adrien Bardes, Jean Ponce, Yann LeCun (2022). *VICReg: Variance-Invariance-Covariance Regularization for Self-Supervised Learning*. International Conference on Learning Representations (ICLR 2022). [arXiv:2105.04906](https://arxiv.org/abs/2105.04906).
4. Mahmoud Assran, Adrien Bardes, David Fan, Quentin Garrido, Russell Howes, Mojtaba Komeili, Matthew Muckley, Ammar Rizvi, Claire Roberts, Koustuv Sinha, et al. (2025). *V-JEPA 2: Self-Supervised Video Models Enable Understanding, Prediction and Planning*. [arXiv:2506.09985](https://arxiv.org/abs/2506.09985).
5. Florian Bordes, Quentin Garrido, Justine T. Kao, Adina Williams, Michael Rabbat, Emmanuel Dupoux (2025). *IntPhys 2: Benchmarking Intuitive Physics Understanding in Complex Synthetic Environments*. [arXiv:2506.09849](https://arxiv.org/abs/2506.09849).
6. Alexander Khazatsky, Karl Pertsch, Suraj Nair, Ashwin Balakrishna, Sudeep Dasari, Siddharth Karamcheti, Soroush Nasiriany, Mohan Kumar Srirama, Lawrence Yunliang Chen, Kirsty Ellis, et al. (2024). *DROID: A Large-Scale In-The-Wild Robot Manipulation Dataset*. [arXiv:2403.12945](https://arxiv.org/abs/2403.12945).
7. Yonathan Efroni, Dipendra Misra, Akshay Krishnamurthy, Alekh Agarwal, John Langford (2022). *Provable RL with Exogenous Distractors via Multistep Inverse Dynamics*. International Conference on Learning Representations (ICLR 2022). [arXiv:2110.08847](https://arxiv.org/abs/2110.08847).
8. Le Song, Jonathan Huang, Alex Smola, Kenji Fukumizu (2009). *Hilbert Space Embeddings of Conditional Distributions with Applications to Dynamical Systems*. Proceedings of the 26th International Conference on Machine Learning (ICML 2009), pp. 961-968. [DOI: 10.1145/1553374.1553497](https://doi.org/10.1145/1553374.1553497).
9. R. Tyrrell Rockafellar, Stanislav Uryasev (2000). *Optimization of Conditional Value-at-Risk*. Journal of Risk, 2(3), pp. 21-41. [DOI: 10.21314/JOR.2000.038](https://doi.org/10.21314/JOR.2000.038).
10. E. S. Page (1954). *Continuous Inspection Schemes*. Biometrika, 41(1-2), pp. 100-115. [DOI: 10.1093/biomet/41.1-2.100](https://doi.org/10.1093/biomet/41.1-2.100).

---

## License

Licensed under the **Apache License 2.0**. See [`LICENSE`](LICENSE).
