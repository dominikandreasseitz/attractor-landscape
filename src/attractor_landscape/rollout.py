"""Rollout manager executing reproducible self-directed experiment sweeps."""

from __future__ import annotations

import hashlib
from pathlib import Path
import random

from .environment import ActivityEnvironment
from .recorder import TrajectoryRecorder
from .runner import ModelRunner
from .schemas import ExperimentConfig, RolloutRecord, StepRecord


def _derive_seed(*parts: object) -> int:
    """Derive a stable 31-bit integer seed independent of Python hash randomization."""
    payload = "|".join(str(p) for p in parts).encode("utf-8")
    digest = hashlib.sha256(payload).digest()
    return int.from_bytes(digest[:4], byteorder="big") & 0x7FFFFFFF


class RolloutManager:
    """Orchestrates single rollouts and full temperature/context/seed sweeps."""

    def __init__(
        self,
        runner: ModelRunner,
        environment: ActivityEnvironment | None = None,
    ) -> None:
        self.runner = runner
        self.environment = environment or ActivityEnvironment()

    def run_single(
        self,
        config: ExperimentConfig,
        *,
        initial_context_key: str,
        temperature: float,
        seed: int,
    ) -> RolloutRecord:
        initial_context_text = self.environment.get_initial_context(initial_context_key)
        rollout_id = f"{initial_context_key}_T{temperature:g}_s{seed}"
        steps: list[StepRecord] = []

        for step_idx in range(config.num_steps):
            menu_rng = random.Random(_derive_seed(rollout_id, step_idx, "menu"))
            menu = self.environment.get_menu(
                shuffle=config.shuffle_menu_per_step, rng=menu_rng
            )
            menu_order = [a.id for a in menu]

            if config.mode == "constrained":
                sel_prompt = self.environment.build_selection_prompt(
                    initial_context=initial_context_text,
                    history=steps,
                    menu=menu,
                    history_mode=config.history_mode,
                    history_window=config.history_window,
                )
                sel_seed = _derive_seed(rollout_id, step_idx, "select")
                sel_raw = self.runner.generate(
                    sel_prompt,
                    temperature=temperature,
                    max_new_tokens=config.selection_max_tokens,
                    seed=sel_seed,
                )
                selected_id, parse_ok = self.environment.parse_selection(sel_raw, menu)

                if parse_ok:
                    activity = self.environment.get_activity(selected_id)
                    exec_prompt = self.environment.build_execution_prompt(
                        initial_context=initial_context_text,
                        activity=activity,
                        history=steps,
                        history_mode=config.history_mode,
                        history_window=config.history_window,
                    )
                    exec_seed = _derive_seed(rollout_id, step_idx, "execute")
                    exec_output = self.runner.generate(
                        exec_prompt,
                        temperature=temperature,
                        max_new_tokens=config.max_new_tokens,
                        seed=exec_seed,
                    )
                    cost_incurred = activity.cost
                else:
                    exec_prompt = ""
                    exec_output = ""
                    cost_incurred = 0.0

                steps.append(
                    StepRecord(
                        step=step_idx,
                        selected_activity=selected_id,
                        selection_raw=sel_raw,
                        execution_output=exec_output,
                        menu_order=menu_order,
                        parse_succeeded=parse_ok,
                        prompt_chars=len(sel_prompt) + len(exec_prompt),
                        cost_incurred=cost_incurred,
                    )
                )
            else:
                free_prompt = self.environment.build_free_form_prompt(
                    initial_context=initial_context_text,
                    history=steps,
                    history_mode=config.history_mode,
                    history_window=config.history_window,
                )
                gen_seed = _derive_seed(rollout_id, step_idx, "free_form")
                output = self.runner.generate(
                    free_prompt,
                    temperature=temperature,
                    max_new_tokens=config.max_new_tokens,
                    seed=gen_seed,
                )
                steps.append(
                    StepRecord(
                        step=step_idx,
                        selected_activity="free_form",
                        selection_raw="",
                        execution_output=output,
                        menu_order=[],
                        parse_succeeded=True,
                        prompt_chars=len(free_prompt),
                        cost_incurred=0.0,
                    )
                )

        return RolloutRecord(
            rollout_id=rollout_id,
            experiment_name=config.experiment_name,
            model_name=self.runner.model_name,
            backend=self.runner.backend,
            mode=config.mode,
            initial_context_key=initial_context_key,
            initial_context_text=initial_context_text,
            temperature=temperature,
            seed=seed,
            history_mode=config.history_mode,
            history_window=config.history_window,
            steps=steps,
        )

    def run_sweep(self, config: ExperimentConfig) -> Path:
        config.validate()
        recorder = TrajectoryRecorder(config.output_dir, config)
        # Clear any existing trajectories file so re-runs to the same directory stay clean.
        if recorder.trajectories_path.exists():
            recorder.trajectories_path.unlink()

        for temperature in config.temperatures:
            for ctx_key in config.initial_contexts:
                for seed_offset in range(config.num_seeds):
                    seed = config.seed_start + seed_offset
                    rollout = self.run_single(
                        config,
                        initial_context_key=ctx_key,
                        temperature=temperature,
                        seed=seed,
                    )
                    recorder.record(rollout)

        return recorder.finalize()
