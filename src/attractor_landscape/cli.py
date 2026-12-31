"""Command-line interface for running and analyzing Phase I experiments."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from .analysis import analyze_rollouts, format_markdown_report
from .recorder import load_rollouts
from .rollout import RolloutManager
from .runner import build_runner
from .schemas import ExperimentConfig


def _cmd_run(args: argparse.Namespace) -> int:
    config = ExperimentConfig.from_json(args.config)
    if args.output_dir:
        config.output_dir = args.output_dir
    if args.backend:
        config.backend = args.backend  # type: ignore[assignment]

    runner = build_runner(
        backend=config.backend,
        model_name=config.model_name,
        extra_kwargs=config.extra_model_kwargs,
    )
    manager = RolloutManager(runner=runner)
    trajectories_path = manager.run_sweep(config)
    print(f"Saved trajectories to {trajectories_path}")
    return 0


def _cmd_analyze(args: argparse.Namespace) -> int:
    rollouts = load_rollouts(args.input)
    report = analyze_rollouts(
        rollouts,
        bootstrap_resamples=args.bootstrap_resamples,
        bootstrap_seed=args.bootstrap_seed,
    )
    markdown = format_markdown_report(report)

    input_path = Path(args.input)
    base_dir = input_path if input_path.is_dir() else input_path.parent
    out_dir = Path(args.output_dir) if args.output_dir else base_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    json_path = out_dir / "analysis.json"
    md_path = out_dir / "analysis_report.md"
    json_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    md_path.write_text(markdown, encoding="utf-8")

    print(markdown)
    print(f"Wrote {json_path} and {md_path}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="attractor-landscape",
        description="Phase I experiment harness for LLM behavioral attractor landscapes.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    run_p = sub.add_parser("run", help="Run a rollout sweep from a JSON config.")
    run_p.add_argument("--config", required=True, help="Path to experiment JSON config.")
    run_p.add_argument("--output-dir", help="Override output_dir from config.")
    run_p.add_argument(
        "--backend",
        choices=["mock", "huggingface"],
        help="Override backend from config.",
    )
    run_p.set_defaults(func=_cmd_run)

    ana_p = sub.add_parser("analyze", help="Analyze recorded rollout trajectories.")
    ana_p.add_argument(
        "--input",
        required=True,
        help="Path to a run directory or trajectories.jsonl file.",
    )
    ana_p.add_argument("--output-dir", help="Directory for analysis outputs.")
    ana_p.add_argument(
        "--bootstrap-resamples",
        type=int,
        default=500,
        help="Number of rollout-clustered bootstrap resamples.",
    )
    ana_p.add_argument(
        "--bootstrap-seed",
        type=int,
        default=42,
        help="Random seed for bootstrap confidence intervals.",
    )
    ana_p.set_defaults(func=_cmd_analyze)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
