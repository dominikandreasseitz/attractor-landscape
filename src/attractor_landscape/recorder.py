"""JSONL trajectory recorder and loader for reproducible experiment outputs."""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path

from .schemas import ExperimentConfig, RolloutRecord


class TrajectoryRecorder:
    """Appends completed rollouts to ``trajectories.jsonl`` inside ``output_dir``."""

    def __init__(self, output_dir: str | Path, config: ExperimentConfig) -> None:
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.config = config
        self.trajectories_path = self.output_dir / "trajectories.jsonl"
        self.config_path = self.output_dir / "config.json"
        self.manifest_path = self.output_dir / "manifest.json"
        self.config.save_json(self.config_path)
        self._count = 0

    def record(self, rollout: RolloutRecord) -> None:
        with self.trajectories_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(rollout.to_dict(), ensure_ascii=False) + "\n")
        self._count += 1

    def finalize(self) -> Path:
        manifest = {
            "experiment_name": self.config.experiment_name,
            "model_name": self.config.model_name,
            "backend": self.config.backend,
            "mode": self.config.mode,
            "num_rollouts": self._count,
            "trajectories_file": self.trajectories_path.name,
            "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        }
        self.manifest_path.write_text(
            json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
        )
        return self.trajectories_path


def load_rollouts(path: str | Path) -> list[RolloutRecord]:
    """Load rollout records from a JSONL file or run directory."""
    target = Path(path)
    if target.is_dir():
        target = target / "trajectories.jsonl"
    if not target.exists():
        raise FileNotFoundError(f"Trajectory file not found: {target}")

    rollouts: list[RolloutRecord] = []
    with target.open("r", encoding="utf-8") as handle:
        for line in handle:
            stripped = line.strip()
            if not stripped:
                continue
            rollouts.append(RolloutRecord.from_dict(json.loads(stripped)))
    return rollouts
