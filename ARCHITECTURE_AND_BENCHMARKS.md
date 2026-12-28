# CH-JEPA v0.2.0: Zero-Pretraining Causal-Hierarchical Audio-Visual World Model

**CH-JEPA v0.2.0** removes **all pretrained vision backbones** (`0% DINOv2`, `0% ImageNet`, `0% transformers`), **all 3D camera calibration matrices** (`0% _project_3d`) in any agent or planner, **all tabletop RGB color heuristics**, **all digitally pasted occlusion boxes**, and **all test-time ground-truth state leakage**.

**Component Breakdown (Learned-From-Scratch Neural Networks vs. Classical Features):**
- **Learned from random initialization (`PyTorch`):** `ScratchWorldModel` (`ScratchKeypointEncoder` + `ScratchFoveatedSloshEncoder` ConvNets + `kp_pred`, `dyn_pred`, `inv_dyn`, `haz_head`, `aud_head`, `edge_pred`, taking RGB alongside fixed Sobel/coordinate channels), `NeuralMDNRampJEPA` (3-mode GMM MLP), `SharpScratchPendulumEncoder` (`Pendulum-v1` keypoint ConvNet), `ScratchIntPhysJEPA` (`train_intphys2_scratch.py`), and `BilinearMetric` (`eval_intphys2_fps8.py`).
- **Classical / hand-designed image & signal features + linear SVD/Ridge/EWRLS:** `ScratchVideoMotionEncoder` (Sobel + 17x17 local avg + 6x6 pooling + centroids for DROID-100, UR5e, and `VideoPhysicsScorer`), 2D block-matching camera stabilization + Sobel/chroma/gap cues (`eval_intphys2_fps8.py`), median-centroid ramp features (`extract_scratch_ramp_episode`), pixel-row band centroids (`CartPole-v1`), 16 kHz FFT `AudioSpecEncoder`, and `parse_image_obstacles_and_occluder` + image-space A*.

---

## 1. Architecture & Mathematical Formulation

### 1.1 Learned Spatial Keypoint & Foveated Slosh Encoders (`ScratchWorldModel`)
- **`ScratchKeypointEncoder` (`96x96 -> K=3` 48x48-precision spatial keypoints + `16-d` pose desc)**: Random-init ConvNet trained under per-episode RGB channel permutations (`_random_hue_augment_episode`), foreground motion salience, entropy & repulsion regularization, and sensorimotor contingency selection (`argmax_k |corr(du_k, ax)| * |corr(dv_k, ay)| * std(v_k)`).
- **`ScratchFoveatedSloshEncoder` (`36x36` differentiable `F.grid_sample` crop -> `28-d` `z_dyn`)**: Random-init ConvNet over crop-normalized patches and oriented edge channels around the learned end-effector keypoint across `(t-2, t-1, t)` (`half_fov=0.175`, `hi_size=224`), trained with Euclidean VICReg (`var_l=3.2, cov_l=1.6`), multi-step latent JEPA rollouts, inverse dynamics (`inv_dyn`), 96-d oriented edge prediction (`edge_pred`), 20-d cross-modal audio prediction (`aud_head`), and 6-step delayed hazard prediction (`haz_head`).
- **Measured Representation Quality**: `Effective Rank = 16.07 / 34` (non-collapsed) and out-of-sample linear probe `R^2(gx, gy, vx, vy, theta, theta_dot) = [0.986, 0.926, 0.721, 0.507, 0.629, 0.661]`.

### 1.2 O(1) Neural Mixture Density World Model (`NeuralMDNRampJEPA`)
To eliminate both MSE mode-averaging collapse and `O(N)` k-NN scaling bottlenecks, `NeuralMDNRampJEPA` models transition dynamics over spatial centroid/motion + 16 kHz FFT audio features as a 3-component Gaussian Mixture Model trained via GMM negative log-likelihood:
$$p(\Delta \mathbf{z}_t \mid \mathbf{z}_t, \text{obs}_{\text{uv}}) = \sum_{m=1}^{3} \pi_m(\mathbf{z}_t, \text{obs}_{\text{uv}})\,\mathcal{N}\!\left(\Delta \mathbf{z}_t \mid \mu_m(\mathbf{z}_t, \text{obs}_{\text{uv}}), \operatorname{diag}(\sigma_m^2)\right).$$
- Constant **`O(1)` latency**: `6.87 ms/rollout` regardless of experience bank size (`35.6x` faster than `244.76 ms` k-NN at `N=200k`), `100.0%` mode recall vs. `30.0%` deterministic MSE, `0.0852` Brier calibration, `0.0858` 24-step physics error.

### 1.3 Multimodal 16 kHz Audio & Image-Space Occlusion Belief Filter
- **`AudioSpecEncoder` (`20-d`)**: 16 log-spaced FFT bands (`40..4000 Hz`) + RMS + crest + slosh-band ratio (`380..850 Hz`) + high-frequency friction shimmer (`1000..2200 Hz`).
- **`OcclusionBeliefFilter` & Image-Space Occlusion Tracking**: Tracks frame-to-frame motion energy drops (`vis_drop`) and foreground barrier spans in 2D image coordinates (`parse_image_obstacles_and_occluder`), gating out occluded visual readings and integrating latent dynamics + audio energy/impact spikes.

### 1.4 3-Level Multi-Stage Hierarchical Planning + Zero-Backprop H10 Adaptation
- **Level 3 (Macro Stage Graph)**: Sequences chained 3D tabletop subgoals across 180-step horizons with mid-mission reversal and unexpected physical bumps.
- **Level 2 (Image-Space Elliptical A\*)**: Computes collision-free UV waypoints around image-space anomalies (`plan_uv_waypoints`).
- **Level 1 (Micro `CVaR_0.22` + H9 Kernel-CME + H10 CUSUM/EWRLS)**: Evaluates 10-step lookahead sequences using learned `haz_head` + H9 Kernel-CME Howard PI values + symmetric top-3 catastrophe subspace + online scalar EWRLS multipliers (`acc_g`, `slo_g`) with CUSUM change-point reset and continual regime memory (`LatentRegimeSlot`).

---

## 2. Verified Benchmark Results (`v0.2.0`, Zero Pretrained Weights)

| Suite / Benchmark | Domain & Protocol (0% DINOv2, 0% GT, 0% `_project_3d`) | Baseline | CH-JEPA v0.2.0 (Ours) | Artifact |
|---|---|---|---|---|
| **1. Multimodal O(1) MDN** | Synthetic 3D Peg Bifurcation (40 MC trials/case) | DetJEPA: `30.0%` recall, `0.615` TV, `0.184` Brier | **`100.0%` recall**, **`0.4225` TV**, **`0.0852` Brier** | `artifacts/real3d_critique4.json` |
| **1. O(1) Scaling Latency** | 24-step multimodal rollout (`N=2k` vs `N=200k`) | k-NN (`N=200k`): `244.76 ms` | **`6.87 ms`** (`35.6x` faster, constant `O(1)`) | `artifacts/real3d_critique4.json` |
| **2. Long-Horizon (Sim)** | Synthetic 3D Ball+Ramp 24-step from 2 frames | Persistence: `0.3274` final err | **`0.0858`** (`100%` accel understood) | `artifacts/real3d_critique4.json` |
| **2. Meta IntPhys 2 (Pure ConvNet)** | Synthetic 3D Unreal/Blender (`fps=8`, `ScratchIntPhysJEPA`) | PixelDiff `46.9%` | **`53.1%` 0-shot / `54.2%` LOSO** | `artifacts/real3d_intphys2_scratch.json` |
| **2. Meta IntPhys 2 (Full `fps=8`)** | Synthetic 3D Unreal/Blender (156 clips: stab + cues + Bilinear) | PixelDiff `46.9%`, Local CME `47.9-53.1%` | **`68.8%` 0-shot (`77.5%` Moving)** / **`71.9%` LOSO (`80.0%` Moving)** | `artifacts/real3d_intphys2_fps8.json` |
| **3. Causal Intervention** | 92% Spurious Lamp `do(action, lamp)` | Naive Pixel CLS: `0.0%` | **`100.0%` Acc** (`0.0715` `do(no_obs)` err) | `artifacts/real3d_critique4.json` |
| **4. 3D Tabletop ConvNet** | Standard Mug & Unseen RGB Channel Permutation | Greedy: `0.0% / 100% spill` | **`100.0%` Goal / `0.0%` Spill** (both Std & Hue-Perm) | `artifacts/real3d_scratch_critique1.json` |
| **4. 3D Occlusion Barrier** | Image-space occlusion tracking (`ScratchWorldModel`) | Stateless: drifts/collides | **`90.0%` Goal / `0.0%` Spill** | `artifacts/real3d_scratch_critique1.json` |
| **4. OOD Adaptation (0 Backprop)** | Tall Glass (`0.26 rad`) & Icy Floor (`1.65x`) & Double Obs | Frozen 0-shot spills/collides | **Tall `100%->83.3%`**, **Ice `100%->83.3%`**, **Dbl `66.7%` (`0%` spill)** | `artifacts/real3d_scratch_critique1.json` |
| **4. Continual Memory Retention** | Return to Standard Mug after 3 OOD worlds | Before OOD: `100.0%` | **`90.0%` Goal / `0.0%` Spill** | `artifacts/real3d_scratch_critique1.json` |
| **5. 3-Level 180-Step Mission** | 4-stage round trip + 2 obs + 3D wall + `t=70` bump | Flat 1-Level MPC: `0.00/4` (`0.0%`) | **`4.00/4` stages (`100.0%` success, `0.0%` spill)** | `artifacts/real3d_critique4.json` |
| **6. Real-World Franka DROID-100** | Real unseen kitchens (`ep 70..81`), classical motion + EWRLS | Persistence: `0.0396 m` / Dropout `0.0421 m` | **`0.0149 m`** 4-step / **`0.0174 m`** under dropout | `artifacts/real3d_droid_internet.json` |
| **6. Real-World UR5e Lab Arm** | Real 5-frame camera blackout, classical motion + belief | Stateless: `0.9459` | **`0.1316`** (`7.2x` error reduction) | `artifacts/real3d_droid_internet.json` |
| **7. External Gymnasium Pixels** | `Pendulum-v1` (ConvNet) & `CartPole-v1` (row-bands), 0% GT | Random `-958.1` / Static OOD `-831.4` & `127.2` | **Pendulum `-133.6` (`-474.5` OOD)** / **CartPole `200.0` (`149.5` OOD)** | `artifacts/real3d_external_gym.json` |

---

## 3. Reproducible Launch Videos (`JEPA/videos/`)
1. `Video1_Can_AI_Predict_Physics.mp4`: Pre-move curved 3D trajectory, collision & counterfactual `do(no_obs)` via O(1) MDN
2. `Video2_AI_Can_Imagine_What_Happens_Next.mp4`: O(1) 3-mode Neural MDN branching vs deterministic MSE collapse
3. `Video3_From_Prediction_to_Action.mp4`: Image-space keypoint ConvNet + A* + CVaR MPC + 3D Occlusion belief tracking
4. `Video4_AI_Learns_a_World_It_Has_Never_Seen.mp4`: Zero-backprop H10 adaptation + unseen RGB channel permutation + double obstacles
5. `Video5_I_Solved_JEPA_Full_Demonstration.mp4`: Integrated flagship run + synthetic 3D & real-world robotics benchmark summary
6. `Video6_MultiStage_And_External_Validation.mp4`: 3-level 180-step 4-stage mission + IntPhys 2 (`fps=8`) + DROID-100/UR5e + Gymnasium

### Reproduction Commands
```bash
cd /Users/nandakishor/Desktop/rlagent/JEPA
/Users/nandakishor/Desktop/rlagent/laya/.venv/bin/python -m pytest
/Users/nandakishor/Desktop/rlagent/laya/.venv/bin/python -u real3d/scratch_jepa.py --eval-only
/Users/nandakishor/Desktop/rlagent/laya/.venv/bin/python -u real3d/eval_multimodal_and_3level.py
/Users/nandakishor/Desktop/rlagent/laya/.venv/bin/python -u real3d/train_intphys2_scratch.py
/Users/nandakishor/Desktop/rlagent/laya/.venv/bin/python -u real3d/eval_intphys2_fps8.py
/Users/nandakishor/Desktop/rlagent/laya/.venv/bin/python -u real3d/eval_droid100_and_internet.py
uv run --with "gymnasium[classic-control]" --with torch --with numpy --with pillow python -u real3d/eval_external_gym.py
/Users/nandakishor/Desktop/rlagent/laya/.venv/bin/python -u real3d/render_5_launch_videos.py
/Users/nandakishor/Desktop/rlagent/laya/.venv/bin/python real3d/render_7_problems_dashboard.py
```
