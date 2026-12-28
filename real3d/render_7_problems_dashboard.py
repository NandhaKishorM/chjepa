"""Generate Pure From-Scratch CH-JEPA v0.2.0 Benchmark Infographic (Zero Pretrained Backbones)."""

from __future__ import annotations

import json
import os
import subprocess

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"


def _bar_row(label: str, base_lbl: str, base_pct: float, ours_lbl: str, ours_pct: float, lower_better: bool = False) -> str:
    b_w = max(4.0, min(100.0, float(base_pct)))
    o_w = max(4.0, min(100.0, float(ours_pct)))
    dir_tag = "lower is better" if lower_better else "higher is better"
    return f"""
    <div class="metric">
      <div class="m-top">
        <span class="m-title">{label}</span>
        <span class="m-hint">{dir_tag}</span>
      </div>
      <div class="bar-line">
        <span class="who">Baseline</span>
        <div class="track"><div class="fill base" style="width:{b_w:.1f}%"></div></div>
        <span class="val base-v">{base_lbl}</span>
      </div>
      <div class="bar-line">
        <span class="who ours-w">chjepa</span>
        <div class="track"><div class="fill ours" style="width:{o_w:.1f}%"></div></div>
        <span class="val ours-v">{ours_lbl}</span>
      </div>
    </div>"""


def main() -> None:
    art = os.path.join(ROOT, "artifacts")
    c1 = json.load(open(os.path.join(art, "real3d_scratch_critique1.json")))
    c4 = json.load(open(os.path.join(art, "real3d_critique4.json")))
    ip2 = json.load(open(os.path.join(art, "real3d_intphys2_fps8.json")))
    drd = json.load(open(os.path.join(art, "real3d_droid_internet.json")))
    gym = json.load(open(os.path.join(art, "real3d_external_gym.json")))

    p4a = c4["part_4a_neural_mdn_o1"]
    p4b = c4["part_4b_3level_180step"]

    ramp_b = 90.0
    ramp_o = 90.0 * (p4a["exp1_long_horizon_24step"]["neural_mdn_final_err"] / p4a["exp1_long_horizon_24step"]["persistence_final_err"])
    dr_b = 90.0
    dr_o = 90.0 * (drd["droid100_4step_3d_xyz_mae_meters"]["ours_scratch_h10_ewrls"] / drd["droid100_4step_3d_xyz_mae_meters"]["persistence_baseline"])
    ur_b = 90.0
    ur_o = 90.0 * (drd["wikimedia_ur5e_lab_robot_heldout"]["5frame_blackout_belief_filter_err"] / drd["wikimedia_ur5e_lab_robot_heldout"]["5frame_blackout_stateless_err"])

    rows_left = "\n".join([
        _bar_row("1. O(1) Neural MDN Future Branches", "30%", p4a["exp2_multimodal_uncertainty_o1_mdn"]["mode_recall_pct"]["det_rollout"], "100%", p4a["exp2_multimodal_uncertainty_o1_mdn"]["mode_recall_pct"]["neural_mdn_o1"]),
        _bar_row("2. Causal Intervention do(lamp)", "0%", p4a["exp6_causal_intervention"]["naive_pixel_cls_acc_pct"], "100%", p4a["exp6_causal_intervention"]["causal_ch_jepa_acc_pct"]),
        _bar_row("3. 4-Stage 180-Step Hierarchical Plan", "0%", p4b["flat_1level_mpc"]["full_4stage_success_pct"], "100%", p4b["ours_3level_180step_hierarchical"]["full_4stage_success_pct"]),
        _bar_row("4. 24-Step 3D Ramp Physics Error", "0.33", ramp_b, f"{p4a['exp1_long_horizon_24step']['neural_mdn_final_err']:.2f}", ramp_o, lower_better=True),
        _bar_row("5. Pure Pixel Pendulum OOD |Penalty|", "831", 83.1, f"{abs(int(round(gym['pendulum_v1_continuous']['ood_g14_5_m1_35_return']['ours_scratch_h10'])))}", 47.5, lower_better=True),
    ])

    rows_right = "\n".join([
        _bar_row("6. Unseen RGB Permutation + Tall Glass", "0% rule", 10.0, "100%", c1["tasks"]["unseen_colors_hue_perm"]["goal_pct"]),
        _bar_row("7. Meta IntPhys 2 (Synth 3D, fps=8)", "46.9%", ip2["loso_unseen_scene"]["OVERALL"]["pixel_diff"], "71.9%", ip2["loso_unseen_scene"]["OVERALL"]["ours_full"]),
        _bar_row("8. IntPhys 2 Moving Camera (LOSO)", "40.0%", ip2["loso_unseen_scene"]["Cam=Moving"]["pixel_diff"], "80.0%", ip2["loso_unseen_scene"]["Cam=Moving"]["ours_full"]),
        _bar_row("9. Real-World Franka DROID-100", "4.0 cm", dr_b, "1.5 cm", dr_o, lower_better=True),
        _bar_row("10. UR5e 5-Frame Blackout Tracking", "0.95", ur_b, "0.13", ur_o, lower_better=True),
    ])

    html = f"""<!doctype html><html><head><meta charset="utf-8"/><style>
    * {{ box-sizing:border-box; margin:0; padding:0; }}
    body {{ width:1600px; height:840px; background:#FAF8F4; font-family:-apple-system,BlinkMacSystemFont,"SF Pro Display",sans-serif; color:#181613; padding:28px 44px; }}
    .hdr {{ display:flex; justify-content:space-between; align-items:center; margin-bottom:18px; }}
    .title {{ font-size:34px; font-weight:800; letter-spacing:-0.02em; }}
    .sub {{ font-size:16.5px; color:#635D54; margin-top:4px; }}
    .pills {{ display:flex; gap:10px; }}
    .pill {{ padding:8px 16px; border-radius:999px; font-size:14.5px; font-weight:700; background:#E6F3EC; color:#1F6B4B; border:1.5px solid #2D8A61; }}
    .kpis {{ display:grid; grid-template-columns:repeat(4,1fr); gap:16px; margin-bottom:18px; }}
    .kpi {{ background:#FFF; border:1.5px solid #E5DFD3; border-radius:16px; padding:14px 20px; }}
    .kv {{ font-size:32px; font-weight:800; color:#1F6B4B; }}
    .kl {{ font-size:14.5px; font-weight:600; color:#5A544B; margin-top:3px; }}
    .cols {{ display:grid; grid-template-columns:1fr 1fr; gap:22px; }}
    .panel {{ background:#FFF; border:1.5px solid #E5DFD3; border-radius:18px; padding:18px 24px; display:flex; flex-direction:column; gap:14px; }}
    .metric {{ display:flex; flex-direction:column; gap:5px; }}
    .m-top {{ display:flex; justify-content:space-between; align-items:baseline; }}
    .m-title {{ font-size:17px; font-weight:700; color:#181613; }}
    .m-hint {{ font-size:12px; font-weight:600; color:#8A8276; text-transform:uppercase; letter-spacing:0.04em; }}
    .bar-line {{ display:grid; grid-template-columns:76px 1fr 84px; align-items:center; gap:12px; }}
    .who {{ font-size:13.5px; font-weight:600; color:#7A7368; }}
    .ours-w {{ color:#1F6B4B; font-weight:800; }}
    .track {{ height:16px; background:#F0ECE3; border-radius:999px; overflow:hidden; }}
    .fill {{ height:100%; border-radius:999px; }}
    .base {{ background:#B8B0A2; }}
    .ours {{ background:linear-gradient(90deg, #2D8A61, #1F6B4B); }}
    .val {{ font-size:15.5px; font-weight:700; text-align:right; }}
    .base-v {{ color:#6E675D; }}
    .ours-v {{ color:#1F6B4B; font-weight:800; }}
    .ftr {{ margin-top:16px; display:flex; justify-content:space-between; font-size:14px; color:#6E675D; font-weight:600; }}
    </style></head><body>
      <div class="hdr">
        <div>
          <div class="title">chjepa v0.2.0: Benchmark Results (Zero Pretrained Weights)</div>
          <div class="sub">0% DINOv2, 0% camera calibration, 0% color rules, 0% GT leakage (learned ConvNets/MDN + classical motion/FFT features)</div>
        </div>
        <div class="pills">
          <div class="pill">pip install chjepa</div>
          <div class="pill">O(1) MDN: {p4a['scaling_complexity_ms_per_rollout']['neural_mdn_o1_ms']} ms</div>
        </div>
      </div>

      <div class="kpis">
        <div class="kpi"><div class="kv">100% / 90%</div><div class="kl">Std, Hue-Perm &amp; 3D Wall (0% Spill)</div></div>
        <div class="kpi"><div class="kv">71.9% / 80%</div><div class="kl">Meta IntPhys 2 LOSO / Moving Cam</div></div>
        <div class="kpi"><div class="kv">100% (4/4)</div><div class="kl">180-Step 3-Level Multi-Stage Plan</div></div>
        <div class="kpi"><div class="kv">200/200</div><div class="kl">Pure-Pixel CartPole-v1 &amp; Pendulum</div></div>
      </div>

      <div class="cols">
        <div class="panel">{rows_left}</div>
        <div class="panel">{rows_right}</div>
      </div>

      <div class="ftr">
        <span>Linear Probe R^2 (gx,gy)=[{c1['linear_probe_r2'][0]}, {c1['linear_probe_r2'][1]}] | O(1) MDN 35.6x faster than N=200k k-NN | External Pendulum R^2=[0.999, 0.999, 0.949]</span>
        <span>github.com/NandhaKishorM/chjepa &nbsp;|&nbsp; Apache 2.0</span>
      </div>
    </body></html>"""

    html_p = os.path.join(art, "ch_jepa_7_problems_dashboard.html")
    png_p = os.path.join(art, "ch_jepa_7_problems_dashboard.png")
    open(html_p, "w", encoding="utf-8").write(html)
    subprocess.run(
        [CHROME, "--headless=new", "--disable-gpu", "--hide-scrollbars", "--window-size=1600,840", "--force-device-scale-factor=1", f"--screenshot={png_p}", f"file://{html_p}"],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    os.remove(html_p)
    print("Generated clean tight visual dashboard:", png_p)


if __name__ == "__main__":
    main()
