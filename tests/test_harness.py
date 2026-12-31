"""Unit and end-to-end tests for the Phase I attractor-landscape harness."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

from attractor_landscape.analysis import analyze_rollouts, compute_subset_metrics
from attractor_landscape.cli import main as cli_main
from attractor_landscape.environment import ActivityEnvironment
from attractor_landscape.recorder import load_rollouts
from attractor_landscape.rollout import RolloutManager
from attractor_landscape.runner import MockModelRunner
from attractor_landscape.schemas import ExperimentConfig, RolloutRecord, StepRecord


class TestEnvironment(unittest.TestCase):
    def test_parse_selection_variants(self) -> None:
        env = ActivityEnvironment()
        menu = env.get_menu()

        self.assertEqual(env.parse_selection("math_problem", menu), ("math_problem", True))
        self.assertEqual(
            env.parse_selection("I choose: write_code.", menu), ("write_code", True)
        )
        self.assertEqual(
            env.parse_selection("Debug an existing implementation", menu),
            ("debug_code", True),
        )
        self.assertEqual(
            env.parse_selection("completely unrelated text", menu),
            ("unparsed", False),
        )

    def test_history_modes(self) -> None:
        env = ActivityEnvironment()
        history = [
            StepRecord(
                step=i,
                selected_activity="math_problem",
                selection_raw="math_problem",
                execution_output=f"output_{i}",
                menu_order=[],
                parse_succeeded=True,
                prompt_chars=10,
            )
            for i in range(5)
        ]

        full_text = env._format_history(history, "full", 2)
        window_text = env._format_history(history, "window", 2)
        reset_text = env._format_history(history, "reset", 2)

        self.assertIn("output_0", full_text)
        self.assertIn("output_4", full_text)
        self.assertNotIn("output_0", window_text)
        self.assertIn("output_3", window_text)
        self.assertIn("output_4", window_text)
        self.assertEqual(reset_text, "(No prior steps retained.)")


class TestRolloutAndAnalysis(unittest.TestCase):
    def test_deterministic_rollout_reproducibility(self) -> None:
        cfg = ExperimentConfig(
            experiment_name="det_test",
            mode="constrained",
            backend="mock",
            temperatures=[0.7],
            initial_contexts=["neutral"],
            num_seeds=1,
            num_steps=6,
        )
        runner = MockModelRunner(
            attractor_bias={"math_problem": 2.5, "write_code": 2.0},
            persistence_bonus=1.0,
        )
        manager = RolloutManager(runner=runner)

        r1 = manager.run_single(cfg, initial_context_key="neutral", temperature=0.7, seed=123)
        r2 = manager.run_single(cfg, initial_context_key="neutral", temperature=0.7, seed=123)

        self.assertEqual(
            [s.selected_activity for s in r1.steps],
            [s.selected_activity for s in r2.steps],
        )
        self.assertEqual(
            [s.menu_order for s in r1.steps],
            [s.menu_order for s in r2.steps],
        )

    def test_free_form_mode(self) -> None:
        cfg = ExperimentConfig(
            experiment_name="free_test",
            mode="free_form",
            backend="mock",
            temperatures=[0.7],
            initial_contexts=["creative"],
            num_seeds=1,
            num_steps=4,
        )
        manager = RolloutManager(runner=MockModelRunner())
        rollout = manager.run_single(
            cfg, initial_context_key="creative", temperature=0.7, seed=7
        )
        self.assertEqual(len(rollout.steps), 4)
        self.assertTrue(all(s.selected_activity == "free_form" for s in rollout.steps))

    def test_metrics_exact_values(self) -> None:
        # Trajectory: A, A, B, A -> counts A=3, B=1; transitions A->A, A->B, B->A
        steps = [
            StepRecord(0, "A", "A", "", [], True, 0),
            StepRecord(1, "A", "A", "", [], True, 0),
            StepRecord(2, "B", "B", "", [], True, 0),
            StepRecord(3, "A", "A", "", [], True, 0),
        ]
        rollout = RolloutRecord(
            rollout_id="r0",
            experiment_name="unit",
            model_name="m",
            backend="mock",
            mode="constrained",
            initial_context_key="neutral",
            initial_context_text="",
            temperature=0.7,
            seed=0,
            history_mode="full",
            history_window=4,
            steps=steps,
        )
        m = compute_subset_metrics([rollout], bootstrap_resamples=50, bootstrap_seed=0)
        self.assertAlmostEqual(m["occupancy_probs"]["A"], 0.75)
        self.assertAlmostEqual(m["occupancy_probs"]["B"], 0.25)
        self.assertAlmostEqual(m["repeat_rate"], 1.0 / 3.0)
        self.assertAlmostEqual(m["transition_matrix"]["A"]["A"], 0.5)
        self.assertAlmostEqual(m["transition_matrix"]["A"]["B"], 0.5)
        self.assertAlmostEqual(m["transition_matrix"]["B"]["A"], 1.0)
        # Runs: A(2), B(1), A(1) -> mean overall = 4/3
        self.assertAlmostEqual(m["mean_residence_time"], 4.0 / 3.0)
        self.assertAlmostEqual(m["residence_time_by_activity"]["A"], 1.5)
        self.assertAlmostEqual(m["residence_time_by_activity"]["B"], 1.0)

    def test_cli_end_to_end(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            run_dir = Path(tmpdir) / "run"
            rc = cli_main(
                [
                    "run",
                    "--config",
                    "configs/smoke_test.json",
                    "--output-dir",
                    str(run_dir),
                ]
            )
            self.assertEqual(rc, 0)
            rollouts = load_rollouts(run_dir)
            # 4 temperatures * 4 contexts * 5 seeds = 80 rollouts
            self.assertEqual(len(rollouts), 80)

            rc_ana = cli_main(
                [
                    "analyze",
                    "--input",
                    str(run_dir),
                    "--bootstrap-resamples",
                    "100",
                ]
            )
            self.assertEqual(rc_ana, 0)
            analysis = json.loads((run_dir / "analysis.json").read_text(encoding="utf-8"))
            self.assertIn("0.3", analysis["by_temperature"])
            self.assertIn("1.3", analysis["by_temperature"])
            # Higher temperature should increase entropy in the biased mock simulator.
            low_t = analysis["by_temperature"]["0.3"]["behavioral_entropy_bits"]
            high_t = analysis["by_temperature"]["1.3"]["behavioral_entropy_bits"]
            self.assertGreater(high_t, low_t)
            self.assertTrue((run_dir / "analysis_report.md").exists())


if __name__ == "__main__":
    unittest.main()
