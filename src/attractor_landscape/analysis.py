"""Behavioral attractor analysis pipeline (Phase I metrics, zero external deps)."""

from __future__ import annotations

from collections import Counter, defaultdict
import math
import random
from typing import Any, Sequence

from .schemas import RolloutRecord


def _shannon_entropy(counts: dict[str, int]) -> float:
    total = sum(counts.values())
    if total == 0:
        return 0.0
    entropy = 0.0
    for count in counts.values():
        if count > 0:
            p = count / total
            entropy -= p * math.log2(p)
    return entropy


def _occupancy_from_rollouts(rollouts: Sequence[RolloutRecord]) -> dict[str, int]:
    counter: Counter[str] = Counter()
    for rollout in rollouts:
        for step in rollout.steps:
            counter[step.selected_activity] += 1
    return dict(counter)


def _repeat_rate_from_rollouts(rollouts: Sequence[RolloutRecord]) -> float:
    same = 0
    total = 0
    for rollout in rollouts:
        for prev, curr in zip(rollout.steps, rollout.steps[1:]):
            total += 1
            if prev.selected_activity == curr.selected_activity:
                same += 1
    return same / total if total else 0.0


def _bootstrap_ci(
    rollouts: Sequence[RolloutRecord],
    metric_fn,
    *,
    num_resamples: int = 500,
    seed: int = 42,
    alpha: float = 0.05,
) -> tuple[float, float]:
    """Rollout-clustered bootstrap confidence interval."""
    n = len(rollouts)
    if n == 0:
        return (0.0, 0.0)
    rng = random.Random(seed)
    samples: list[float] = []
    for _ in range(num_resamples):
        drawn = [rollouts[rng.randrange(n)] for _ in range(n)]
        samples.append(metric_fn(drawn))
    samples.sort()
    lo_idx = max(0, int((alpha / 2.0) * len(samples)))
    hi_idx = min(len(samples) - 1, int((1.0 - alpha / 2.0) * len(samples)) - 1)
    return (samples[lo_idx], samples[hi_idx])


def compute_subset_metrics(
    rollouts: Sequence[RolloutRecord],
    *,
    bootstrap_resamples: int = 500,
    bootstrap_seed: int = 42,
) -> dict[str, Any]:
    """Compute occupancy, entropy, transitions, residence times, and repeat rate."""
    if not rollouts:
        return {
            "num_rollouts": 0,
            "num_steps": 0,
            "parse_failure_rate": 0.0,
            "behavioral_entropy_bits": 0.0,
            "behavioral_entropy_ci95": [0.0, 0.0],
            "normalized_entropy": 0.0,
            "repeat_rate": 0.0,
            "repeat_rate_ci95": [0.0, 0.0],
            "transition_entropy_bits": 0.0,
            "mean_residence_time": 0.0,
            "residence_time_by_activity": {},
            "occupancy_counts": {},
            "occupancy_probs": {},
            "transition_counts": {},
            "transition_matrix": {},
        }

    counts = _occupancy_from_rollouts(rollouts)
    total_steps = sum(counts.values())
    parse_failures = sum(
        1 for r in rollouts for s in r.steps if not s.parse_succeeded
    )
    occupancy_probs = {
        k: v / total_steps for k, v in sorted(counts.items(), key=lambda item: (-item[1], item[0]))
    }

    entropy = _shannon_entropy(counts)
    num_categories = len(counts)
    norm_entropy = entropy / math.log2(num_categories) if num_categories > 1 else 0.0

    # Transition matrix and conditional entropy.
    trans_counts: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    total_transitions = 0
    for rollout in rollouts:
        for prev, curr in zip(rollout.steps, rollout.steps[1:]):
            trans_counts[prev.selected_activity][curr.selected_activity] += 1
            total_transitions += 1

    trans_matrix: dict[str, dict[str, float]] = {}
    weighted_trans_entropy = 0.0
    for src in sorted(trans_counts):
        row = dict(sorted(trans_counts[src].items()))
        row_total = sum(row.values())
        trans_matrix[src] = {dst: c / row_total for dst, c in row.items()}
        if total_transitions > 0:
            weighted_trans_entropy += (row_total / total_transitions) * _shannon_entropy(row)

    # Residence times (consecutive run lengths).
    runs_by_activity: dict[str, list[int]] = defaultdict(list)
    all_runs: list[int] = []
    for rollout in rollouts:
        if not rollout.steps:
            continue
        current = rollout.steps[0].selected_activity
        run_len = 1
        for step in rollout.steps[1:]:
            if step.selected_activity == current:
                run_len += 1
            else:
                runs_by_activity[current].append(run_len)
                all_runs.append(run_len)
                current = step.selected_activity
                run_len = 1
        runs_by_activity[current].append(run_len)
        all_runs.append(run_len)

    mean_res_by_act = {
        k: sum(v) / len(v) for k, v in sorted(runs_by_activity.items())
    }
    mean_res_overall = sum(all_runs) / len(all_runs) if all_runs else 0.0

    repeat_rate = _repeat_rate_from_rollouts(rollouts)
    entropy_ci = _bootstrap_ci(
        rollouts,
        lambda rs: _shannon_entropy(_occupancy_from_rollouts(rs)),
        num_resamples=bootstrap_resamples,
        seed=bootstrap_seed,
    )
    repeat_ci = _bootstrap_ci(
        rollouts,
        _repeat_rate_from_rollouts,
        num_resamples=bootstrap_resamples,
        seed=bootstrap_seed + 1,
    )

    return {
        "num_rollouts": len(rollouts),
        "num_steps": total_steps,
        "parse_failure_rate": parse_failures / total_steps if total_steps else 0.0,
        "behavioral_entropy_bits": entropy,
        "behavioral_entropy_ci95": [entropy_ci[0], entropy_ci[1]],
        "normalized_entropy": norm_entropy,
        "repeat_rate": repeat_rate,
        "repeat_rate_ci95": [repeat_ci[0], repeat_ci[1]],
        "transition_entropy_bits": weighted_trans_entropy,
        "mean_residence_time": mean_res_overall,
        "residence_time_by_activity": mean_res_by_act,
        "occupancy_counts": dict(sorted(counts.items(), key=lambda item: (-item[1], item[0]))),
        "occupancy_probs": occupancy_probs,
        "transition_counts": {k: dict(sorted(v.items())) for k, v in sorted(trans_counts.items())},
        "transition_matrix": trans_matrix,
    }


def analyze_rollouts(
    rollouts: Sequence[RolloutRecord],
    *,
    bootstrap_resamples: int = 500,
    bootstrap_seed: int = 42,
) -> dict[str, Any]:
    """Produce overall, per-temperature, and per-context behavioral summaries."""
    by_temp: dict[float, list[RolloutRecord]] = defaultdict(list)
    by_ctx: dict[str, list[RolloutRecord]] = defaultdict(list)
    for rollout in rollouts:
        by_temp[rollout.temperature].append(rollout)
        by_ctx[rollout.initial_context_key].append(rollout)

    return {
        "overall": compute_subset_metrics(
            rollouts,
            bootstrap_resamples=bootstrap_resamples,
            bootstrap_seed=bootstrap_seed,
        ),
        "by_temperature": {
            f"{temp:g}": compute_subset_metrics(
                rs,
                bootstrap_resamples=bootstrap_resamples,
                bootstrap_seed=bootstrap_seed,
            )
            for temp, rs in sorted(by_temp.items())
        },
        "by_initial_context": {
            ctx: compute_subset_metrics(
                rs,
                bootstrap_resamples=bootstrap_resamples,
                bootstrap_seed=bootstrap_seed,
            )
            for ctx, rs in sorted(by_ctx.items())
        },
    }


def format_markdown_report(report: dict[str, Any]) -> str:
    """Render an analysis dictionary into a concise Markdown summary."""
    overall = report["overall"]
    lines = [
        "# Behavioral Attractor Analysis Report",
        "",
        "## Overall",
        "",
        f"- **Rollouts:** {overall['num_rollouts']}",
        f"- **Total steps:** {overall['num_steps']}",
        f"- **Behavioral entropy:** {overall['behavioral_entropy_bits']:.3f} bits "
        f"(95% CI [{overall['behavioral_entropy_ci95'][0]:.3f}, "
        f"{overall['behavioral_entropy_ci95'][1]:.3f}])",
        f"- **Transition entropy:** {overall['transition_entropy_bits']:.3f} bits",
        f"- **Repeat rate:** {overall['repeat_rate']:.3f} "
        f"(95% CI [{overall['repeat_rate_ci95'][0]:.3f}, "
        f"{overall['repeat_rate_ci95'][1]:.3f}])",
        f"- **Mean residence time:** {overall['mean_residence_time']:.2f} steps",
        f"- **Parse failure rate:** {overall['parse_failure_rate']:.3f}",
        "",
        "### Activity Occupancy",
        "",
        "| Activity | Count | Share | Mean Residence Time |",
        "|---|---:|---:|---:|",
    ]
    for act_id, prob in overall["occupancy_probs"].items():
        count = overall["occupancy_counts"][act_id]
        res = overall["residence_time_by_activity"].get(act_id, 0.0)
        lines.append(f"| `{act_id}` | {count} | {prob:.1%} | {res:.2f} |")

    lines.extend(
        [
            "",
            "## By Temperature",
            "",
            "| Temperature | Entropy (bits) | Transition H (bits) | Repeat Rate | Mean Residence |",
            "|---:|---:|---:|---:|---:|",
        ]
    )
    for temp, metrics in report["by_temperature"].items():
        lines.append(
            f"| {temp} | {metrics['behavioral_entropy_bits']:.3f} | "
            f"{metrics['transition_entropy_bits']:.3f} | "
            f"{metrics['repeat_rate']:.3f} | "
            f"{metrics['mean_residence_time']:.2f} |"
        )

    lines.extend(
        [
            "",
            "## By Initial Context",
            "",
            "| Context | Entropy (bits) | Transition H (bits) | Repeat Rate | Mean Residence |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for ctx, metrics in report["by_initial_context"].items():
        lines.append(
            f"| `{ctx}` | {metrics['behavioral_entropy_bits']:.3f} | "
            f"{metrics['transition_entropy_bits']:.3f} | "
            f"{metrics['repeat_rate']:.3f} | "
            f"{metrics['mean_residence_time']:.2f} |"
        )

    return "\n".join(lines) + "\n"
