"""Command-Line Interface for `chjepa`."""

from __future__ import annotations

import argparse
import json

from .demos import CHJEPADemo


def main() -> None:
    parser = argparse.ArgumentParser(prog="chjepa", description="CH-JEPA World Model CLI & Reproducible Demos")
    sub = parser.add_subparsers(dest="cmd")

    p_demo = sub.add_parser("demo", help="Replicate CH-JEPA demonstrations (1..5 or all)")
    p_demo.add_argument("--video", default="all", choices=["1", "2", "3", "4", "5", "all"])
    p_demo.add_argument("--fast", action="store_true", help="Run shorter quickstart trial counts")

    sub.add_parser("info", help="Print package version and module overview")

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
    else:
        from . import __version__
        print(f"chjepa v{__version__} — Causal-Hierarchical Audio-Visual Occlusion-Aware JEPA")
        print("Quickstart: `chjepa demo --video all --fast`")


if __name__ == "__main__":
    main()
