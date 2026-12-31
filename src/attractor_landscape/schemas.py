"""Core data schemas for experiments, environments, and rollout trajectories."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
from typing import Any, Literal

ExperimentMode = Literal["constrained", "free_form"]
HistoryMode = Literal["full", "window", "reset"]
BackendType = Literal["mock", "huggingface"]


@dataclass(frozen=True)
class Activity:
    """A single selectable activity in the controlled Phase I environment.

    The ``cost`` field reserves an extension point for Phase V cost-sensitive
    experiments (e.g., extra token budget or switching penalty).
    """

    id: str
    label: str
    description: str
    cost: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class StepRecord:
    """One activity selection and execution step within a rollout."""

    step: int
    selected_activity: str
    selection_raw: str
    execution_output: str
    menu_order: list[str]
    parse_succeeded: bool
    prompt_chars: int
    cost_incurred: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "StepRecord":
        return cls(**data)


@dataclass
class RolloutRecord:
    """Complete record of one self-directed rollout trajectory."""

    rollout_id: str
    experiment_name: str
    model_name: str
    backend: str
    mode: ExperimentMode
    initial_context_key: str
    initial_context_text: str
    temperature: float
    seed: int
    history_mode: HistoryMode
    history_window: int
    steps: list[StepRecord]
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["steps"] = [s.to_dict() for s in self.steps]
        return payload

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "RolloutRecord":
        steps = [StepRecord.from_dict(s) for s in data["steps"]]
        kwargs = {k: v for k, v in data.items() if k != "steps"}
        return cls(steps=steps, **kwargs)


@dataclass
class ExperimentConfig:
    """Declarative configuration for a reproducible experimental sweep."""

    experiment_name: str = "phase1_default"
    mode: ExperimentMode = "constrained"
    backend: BackendType = "mock"
    model_name: str = "mock-attractor-model"
    temperatures: list[float] = field(default_factory=lambda: [0.3, 0.7, 1.0, 1.3])
    initial_contexts: list[str] = field(
        default_factory=lambda: ["neutral", "technical", "creative", "social"]
    )
    num_seeds: int = 50
    seed_start: int = 0
    num_steps: int = 12
    max_new_tokens: int = 256
    selection_max_tokens: int = 32
    history_mode: HistoryMode = "full"
    history_window: int = 4
    output_dir: str = "runs/phase1_default"
    shuffle_menu_per_step: bool = True
    extra_model_kwargs: dict[str, Any] = field(default_factory=dict)

    def validate(self) -> None:
        if self.mode not in ("constrained", "free_form"):
            raise ValueError(f"Invalid mode: {self.mode}")
        if self.history_mode not in ("full", "window", "reset"):
            raise ValueError(f"Invalid history_mode: {self.history_mode}")
        if self.backend not in ("mock", "huggingface"):
            raise ValueError(f"Invalid backend: {self.backend}")
        if not self.temperatures:
            raise ValueError("temperatures must be non-empty")
        if any(t <= 0 for t in self.temperatures):
            raise ValueError("all temperatures must be > 0")
        if not self.initial_contexts:
            raise ValueError("initial_contexts must be non-empty")
        if self.num_seeds < 1:
            raise ValueError("num_seeds must be >= 1")
        if self.num_steps < 1:
            raise ValueError("num_steps must be >= 1")
        if self.history_mode == "window" and self.history_window < 1:
            raise ValueError("history_window must be >= 1 when history_mode='window'")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_json(cls, path: str | Path) -> "ExperimentConfig":
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        cfg = cls(**raw)
        cfg.validate()
        return cfg

    def save_json(self, path: str | Path) -> None:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(self.to_dict(), indent=2) + "\n", encoding="utf-8")
