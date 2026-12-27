"""Command-Line Interface for `chjepa` (demos + custom user video/CSV inputs)."""

from __future__ import annotations

import argparse
import glob
import json
import os

from .demos import CHJEPADemo
from .world_model import JEPAWorldModel, VideoPhysicsScorer


def main() -> None:
    parser = argparse.ArgumentParser(prog="chjepa", description="CH-JEPA World Model CLI")
    sub = parser.add_subparsers(dest="cmd")

    p_demo = sub.add_parser("demo", help="Replicate CH-JEPA demonstrations (1..5 or all)")
    p_demo.add_argument("--video", default="all", choices=["1", "2", "3", "4", "5", "all"])
    p_demo.add_argument("--fast", action="store_true", help="Run shorter quickstart trial counts")

    p_score = sub.add_parser("score-video", help="Train on user normal videos and score a test video for physics anomalies")
    p_score.add_argument("--train-dir", required=True, help="Directory of normal `.mp4`/`.webm` clips")
    p_score.add_argument("--test-video", required=True, help="Path to user video to score")
    p_score.add_argument("--fps", type=int, default=4)

    p_pred = sub.add_parser("predict-video", help="Predict K multimodal future latent branches from user videos")
    p_pred.add_argument("--train-dir", required=True, help="Directory of user training videos")
    p_pred.add_argument("--input-video", required=True, help="User input video (uses first 2 frames as context)")
    p_pred.add_argument("--steps", type=int, default=12)
    p_pred.add_argument("--particles", type=int, default=16)

    sub.add_parser("info", help="Print package version and usage overview")

    args = parser.parse_args()
    if args.cmd == "demo":
        d = CHJEPADemo(fast=args.fast)
        if args.video == "1":
            out = d.run_video1_physics()
        elif args.video == "2":
            out = d.run_video2_multimodal()
        elif args.video == "3":
            out = d.run_video3_planning()
        elif args.video == "4":
            out = d.run_video4_ood()
        elif args.video == "5":
            out = d.run_video5_flagship()
        else:
            out = d.run_all(fast=args.fast)
        print(json.dumps(out, indent=2))
    elif args.cmd == "score-video":
        clips = sorted(glob.glob(os.path.join(args.train_dir, "*.mp4")) + glob.glob(os.path.join(args.train_dir, "*.webm")))
        scorer = VideoPhysicsScorer(fps=args.fps).fit_normal_videos(clips)
        print(json.dumps(scorer.score_video(args.test_video), indent=2))
    elif args.cmd == "predict-video":
        clips = sorted(glob.glob(os.path.join(args.train_dir, "*.mp4")) + glob.glob(os.path.join(args.train_dir, "*.webm")))
        wm = JEPAWorldModel(n_particles=args.particles).fit_videos(clips)
        z_seq = wm.encode(args.input_video)
        trajs, probs = wm.rollout_multimodal(z_seq[min(1, len(z_seq) - 1)], steps=args.steps)
        print(json.dumps({"particles_shape": list(trajs.shape), "branch_probs": probs.tolist()}, indent=2))
    else:
        from . import __version__
        print(f"chjepa v{__version__} - JEPA World Model Implementation")
        print("User video scoring: `chjepa score-video --train-dir ./clips --test-video ./test.mp4`")
        print("Replicate demos:    `chjepa demo --video all --fast`")


if __name__ == "__main__":
    main()
