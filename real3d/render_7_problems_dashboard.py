"""Generate Clean, Visual, High-Impact Benchmark Infographic (Zero Text Walls) for CH-JEPA."""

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
    ch7 = json.load(open(os.path.join(art, "ch_jepa_all_7_results.json")))
    ip2 = json.load(open(os.path.join(art, "real3d_intphys2.json")))["zero_shot_debug_to_main"]
    drd = json.load(open(os.path.join(art, "real3d_droid_internet.json")))

    e1 = ch7["exp1_long_horizon_physics"]
    e2 = ch7["exp2_multimodal_uncertainty"]
    e3 = ch7["exp3_planning_and_3d_occlusion"]
    e4 = ch7["exp4_ood_and_continual_memory"]
    e6 = ch7["exp6_causal_counterfactuals"]

    ramp_b = 90.0
    ramp_o = 90.0 * (e1["ch_jepa_final_err"] / e1["persistence_final_err"])
    dr_b = 90.0
    dr_o = 90.0 * (drd["droid100_4step_3d_xyz_mae_meters"]["ours_dinov2_h10_ewrls"] / drd["droid100_4step_3d_xyz_mae_meters"]["persistence_baseline"])
    ur_b = 90.0
    ur_o = 90.0 * (drd["wikimedia_ur5e_lab_robot_occlusion_latent_err"]["ours_occlusion_belief_filter"] / drd["wikimedia_ur5e_lab_robot_occlusion_latent_err"]["stateless_dinov2"])

    rows_left = "\n".join([
        _bar_row("1. Predict Multiple Futures", "30%", e2["mode_recall_pct"]["det_jepa"], "100%", e2["mode_recall_pct"]["ch_jepa_cme"]),
        _bar_row("2. Causal vs. Background Trap", "50%", e6["spurious_lamp_intervention_acc_pct"]["naive_cls_correlational"], "100%", e6["spurious_lamp_intervention_acc_pct"]["causal_ch_jepa"]),
        _bar_row("3. Safe Robot Goal (With Obstacles)", "0%", e3["MyopicGreedy"]["goal_success_pct"], "100%", e3["CH_JEPA_H9"]["goal_success_pct"]),
        _bar_row("4. 24-Step 3D Physics Error", "0.33", ramp_b, "0.12", ramp_o, lower_better=True),
    ])

    rows_right = "\n".join([
        _bar_row("5. Icy Floor (No Retraining)", "20%", e4["icy_surface"]["CH_JEPA_H9_0shot"]["goal_success_pct"], "83%", e4["icy_surface"]["CH_JEPA_H10_adapted"]["goal_success_pct"]),
        _bar_row("6. Real 3D Physics (Meta IntPhys 2)", "58.3%", ip2["OVERALL_MAIN"]["stateless_dinov2_acc"], "63.9%", ip2["OVERALL_MAIN"]["ours_occlusion_cme_acc"]),
        _bar_row("7. Real Franka Robot Error (4-Step)", "4.0 cm", dr_b, "1.5 cm", dr_o, lower_better=True),
        _bar_row("8. Real Lab Arm Behind Wall Error", "0.71", ur_b, "0.44", ur_o, lower_better=True),
    ])

    html = f"""<!doctype html><html><head><meta charset="utf-8"/><style>
    * {{ box-sizing:border-box; margin:0; padding:0; }}
    body {{ width:1600px; height:748px; background:#FAF8F4; font-family:-apple-system,BlinkMacSystemFont,"SF Pro Display",sans-serif; color:#181613; padding:30px 44px; }}
    .hdr {{ display:flex; justify-content:space-between; align-items:center; margin-bottom:20px; }}
    .title {{ font-size:35px; font-weight:800; letter-spacing:-0.02em; }}
    .sub {{ font-size:17px; color:#635D54; margin-top:4px; }}
    .pills {{ display:flex; gap:10px; }}
    .pill {{ padding:9px 18px; border-radius:999px; font-size:15px; font-weight:700; background:#E6F3EC; color:#1F6B4B; border:1.5px solid #2D8A61; }}
    .kpis {{ display:grid; grid-template-columns:repeat(4,1fr); gap:16px; margin-bottom:20px; }}
    .kpi {{ background:#FFF; border:1.5px solid #E5DFD3; border-radius:16px; padding:14px 20px; }}
    .kv {{ font-size:33px; font-weight:800; color:#1F6B4B; }}
    .kl {{ font-size:15px; font-weight:600; color:#5A544B; margin-top:3px; }}
    .cols {{ display:grid; grid-template-columns:1fr 1fr; gap:22px; }}
    .panel {{ background:#FFF; border:1.5px solid #E5DFD3; border-radius:18px; padding:20px 24px; display:flex; flex-direction:column; gap:16px; }}
    .metric {{ display:flex; flex-direction:column; gap:6px; }}
    .m-top {{ display:flex; justify-content:space-between; align-items:baseline; }}
    .m-title {{ font-size:17.5px; font-weight:700; color:#181613; }}
    .m-hint {{ font-size:12.5px; font-weight:600; color:#8A8276; text-transform:uppercase; letter-spacing:0.04em; }}
    .bar-line {{ display:grid; grid-template-columns:80px 1fr 88px; align-items:center; gap:12px; }}
    .who {{ font-size:14px; font-weight:600; color:#7A7368; }}
    .ours-w {{ color:#1F6B4B; font-weight:800; }}
    .track {{ height:17px; background:#F0ECE3; border-radius:999px; overflow:hidden; }}
    .fill {{ height:100%; border-radius:999px; }}
    .base {{ background:#B8B0A2; }}
    .ours {{ background:linear-gradient(90deg, #2D8A61, #1F6B4B); }}
    .val {{ font-size:16px; font-weight:700; text-align:right; }}
    .base-v {{ color:#6E675D; }}
    .ours-v {{ color:#1F6B4B; font-weight:800; }}
    .ftr {{ margin-top:16px; display:flex; justify-content:space-between; font-size:14.5px; color:#6E675D; font-weight:600; }}
    </style></head><body>
      <div class="hdr">
        <div>
          <div class="title">chjepa: Benchmark Results</div>
          <div class="sub">JEPA world model for physics, uncertainty, robot planning, and real 3D video</div>
        </div>
        <div class="pills">
          <div class="pill">pip install chjepa</div>
          <div class="pill">13.7 ms per step</div>
        </div>
      </div>

      <div class="kpis">
        <div class="kpi"><div class="kv">100%</div><div class="kl">Safe Goal (Std &amp; 3D Wall)</div></div>
        <div class="kpi"><div class="kv">100%</div><div class="kl">All Future Branches Predicted</div></div>
        <div class="kpi"><div class="kv">63.9%</div><div class="kl">Meta IntPhys 2 (vs V-JEPA2 61.3%)</div></div>
        <div class="kpi"><div class="kv">90-100%</div><div class="kl">Memory Kept After New Worlds</div></div>
      </div>

      <div class="cols">
        <div class="panel">{rows_left}</div>
        <div class="panel">{rows_right}</div>
      </div>

      <div class="ftr">
        <span>Audio + Vision Hidden Bump Error: 0.59 vs 0.79 vision-only (-24.5%) &nbsp;|&nbsp; Representation Rank: 34/64 (No Collapse)</span>
        <span>github.com/NandhaKishorM/chjepa &nbsp;|&nbsp; Apache 2.0</span>
      </div>
    </body></html>"""

    html_p = os.path.join(art, "ch_jepa_7_problems_dashboard.html")
    png_p = os.path.join(art, "ch_jepa_7_problems_dashboard.png")
    open(html_p, "w", encoding="utf-8").write(html)
    subprocess.run(
        [CHROME, "--headless=new", "--disable-gpu", "--hide-scrollbars", "--window-size=1600,748", "--force-device-scale-factor=1", f"--screenshot={png_p}", f"file://{html_p}"],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    os.remove(html_p)
    print("Generated clean tight visual dashboard:", png_p)


if __name__ == "__main__":
    main()
