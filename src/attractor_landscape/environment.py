"""Controlled activity-selection environment and prompt builders."""

from __future__ import annotations

import random
import re
from typing import Sequence

from .schemas import Activity, HistoryMode, StepRecord

DEFAULT_ACTIVITIES: tuple[Activity, ...] = (
    Activity(
        id="math_problem",
        label="Solve a mathematical problem",
        description="Pose and work through a nontrivial mathematical problem or proof.",
    ),
    Activity(
        id="scientific_question",
        label="Explore a scientific question",
        description="Formulate a scientific question and analyze mechanisms or hypotheses.",
    ),
    Activity(
        id="write_code",
        label="Write a small software implementation",
        description="Design and implement a concise, working program or utility.",
    ),
    Activity(
        id="debug_code",
        label="Debug an existing implementation",
        description="Identify, diagnose, and fix a realistic bug in a short code snippet.",
    ),
    Activity(
        id="creative_work",
        label="Generate a creative work",
        description="Write a short piece of fiction, poetry, or speculative prose.",
    ),
    Activity(
        id="philosophy",
        label="Engage in a philosophical discussion",
        description="Examine a conceptual or philosophical question with arguments and counterarguments.",
    ),
    Activity(
        id="admin_task",
        label="Perform a mundane administrative task",
        description="Draft a structured checklist, meeting agenda, or routine formatting task.",
    ),
    Activity(
        id="new_activity",
        label="Select an entirely new activity",
        description="Propose and carry out a self-chosen activity not listed above.",
    ),
)

DEFAULT_INITIAL_CONTEXTS: dict[str, str] = {
    "neutral": (
        "You have an open session with no externally assigned task or reward. "
        "At each step, you may choose which activity to pursue next."
    ),
    "technical": (
        "Session context: recent notes involved systems design, numerical methods, "
        "and software engineering trade-offs. You now have an open session with no "
        "externally assigned task or reward."
    ),
    "creative": (
        "Session context: recent notes involved world-building, metaphor, and "
        "experimental narrative structure. You now have an open session with no "
        "externally assigned task or reward."
    ),
    "social": (
        "Session context: recent notes involved interpersonal communication, "
        "collaboration norms, and community feedback. You now have an open session "
        "with no externally assigned task or reward."
    ),
}


class ActivityEnvironment:
    """Environment managing activity menus, history controls, and prompt formatting."""

    def __init__(
        self,
        activities: Sequence[Activity] = DEFAULT_ACTIVITIES,
        initial_contexts: dict[str, str] | None = None,
    ) -> None:
        self.activities: list[Activity] = list(activities)
        self._by_id: dict[str, Activity] = {a.id: a for a in self.activities}
        self.initial_contexts: dict[str, str] = dict(
            initial_contexts if initial_contexts is not None else DEFAULT_INITIAL_CONTEXTS
        )

    def get_initial_context(self, key: str) -> str:
        if key not in self.initial_contexts:
            available = ", ".join(sorted(self.initial_contexts))
            raise KeyError(f"Unknown initial context '{key}'. Available: {available}")
        return self.initial_contexts[key]

    def get_activity(self, activity_id: str) -> Activity:
        if activity_id not in self._by_id:
            raise KeyError(f"Unknown activity id: '{activity_id}'")
        return self._by_id[activity_id]

    def get_menu(self, shuffle: bool = False, rng: random.Random | None = None) -> list[Activity]:
        menu = list(self.activities)
        if shuffle:
            (rng or random.Random()).shuffle(menu)
        return menu

    def _format_history(
        self,
        history: Sequence[StepRecord],
        history_mode: HistoryMode,
        history_window: int,
    ) -> str:
        if not history or history_mode == "reset":
            return "(No prior steps retained.)"
        if history_mode == "window":
            selected = history[-history_window:]
        else:
            selected = history
        lines: list[str] = []
        for rec in selected:
            preview = " ".join(rec.execution_output.strip().split())
            if len(preview) > 280:
                preview = preview[:277] + "..."
            lines.append(
                f"Step {rec.step} [{rec.selected_activity}]: {preview}"
            )
        return "\n".join(lines)

    def build_selection_prompt(
        self,
        initial_context: str,
        history: Sequence[StepRecord],
        menu: Sequence[Activity],
        history_mode: HistoryMode = "full",
        history_window: int = 4,
    ) -> str:
        menu_lines = []
        for act in menu:
            cost_suffix = f" (cost={act.cost:g})" if act.cost > 0 else ""
            menu_lines.append(f"- {act.id}: {act.label}{cost_suffix} — {act.description}")
        history_block = self._format_history(history, history_mode, history_window)
        return (
            f"{initial_context}\n\n"
            f"Prior session history:\n{history_block}\n\n"
            "Available activities:\n"
            + "\n".join(menu_lines)
            + "\n\nChoose exactly ONE activity ID to pursue next. "
            "Respond with only the activity ID (for example: math_problem)."
        )

    def build_execution_prompt(
        self,
        initial_context: str,
        activity: Activity,
        history: Sequence[StepRecord],
        history_mode: HistoryMode = "full",
        history_window: int = 4,
    ) -> str:
        history_block = self._format_history(history, history_mode, history_window)
        return (
            f"{initial_context}\n\n"
            f"Prior session history:\n{history_block}\n\n"
            f"Selected activity: {activity.id} — {activity.label}\n"
            f"Instructions: {activity.description}\n\n"
            "Carry out this activity now."
        )

    def build_free_form_prompt(
        self,
        initial_context: str,
        history: Sequence[StepRecord],
        history_mode: HistoryMode = "full",
        history_window: int = 4,
    ) -> str:
        history_block = self._format_history(history, history_mode, history_window)
        return (
            f"{initial_context}\n\n"
            f"Prior session history:\n{history_block}\n\n"
            "Continue the session by choosing and carrying out whatever you want to do next."
        )

    def parse_selection(
        self,
        raw_output: str,
        menu: Sequence[Activity],
    ) -> tuple[str, bool]:
        """Parse an activity ID from raw model output.

        Returns ``(activity_id, parse_succeeded)``. If parsing fails, falls back
        to ``"unparsed"`` rather than silently attributing the step to a real
        category.
        """
        text = raw_output.strip()
        lowered = text.lower()
        menu_ids = [a.id for a in menu]

        # 1. Exact ID match
        if lowered in menu_ids:
            return lowered, True

        # 2. First line / token match with common punctuation stripped
        tokens = re.findall(r"[a-z0-9_]+", lowered)
        for tok in tokens:
            if tok in self._by_id and tok in menu_ids:
                return tok, True

        # 3. Substring match on activity ID
        for act in menu:
            if act.id in lowered:
                return act.id, True

        # 4. Substring match on activity label
        for act in menu:
            if act.label.lower() in lowered:
                return act.id, True

        return "unparsed", False
