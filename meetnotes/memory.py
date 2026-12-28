"""Corrections memory: what users changed, fed back into the next prompt.

Each correction stores the notes the agent wrote and the notes the user kept.
The next run gets the most recent corrected notes as style examples, plus any
rules the user wrote ("owners as names", "max 5 decisions").
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class Memory:
    path: Path | None = None
    corrections: list[dict] = field(default_factory=list)
    rules: list[str] = field(default_factory=list)

    @classmethod
    def load(cls, path: str | Path) -> "Memory":
        path = Path(path)
        if path.exists():
            d = json.loads(path.read_text(encoding="utf-8"))
            return cls(path, d.get("corrections", []), d.get("rules", []))
        return cls(path)

    def save(self) -> None:
        if self.path:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text(json.dumps(
                {"corrections": self.corrections, "rules": self.rules}, indent=2), encoding="utf-8")

    def add_correction(self, meeting_id: str, generated: dict, corrected: dict) -> None:
        self.corrections.append({"meeting_id": meeting_id, "generated": generated, "corrected": corrected})
        self.save()

    def add_rule(self, rule: str) -> None:
        if rule.strip() and rule.strip() not in self.rules:
            self.rules.append(rule.strip())
            self.save()

    def prompt_block(self, k: int = 2) -> str:
        """Text appended to the writing prompt. Empty when nothing was learned yet."""
        parts = []
        if self.rules:
            parts.append("Rules from the user:\n" + "\n".join(f"- {r}" for r in self.rules))
        examples = self.corrections[-k:]
        if examples:
            shown = []
            for c in examples:
                kept = {cat: [i["text"] if isinstance(i, dict) else i for i in c["corrected"].get(cat, [])]
                        for cat in ("decisions", "action_items", "open_points")}
                shown.append(json.dumps(kept, ensure_ascii=False))
            parts.append(
                "Notes the user approved after editing earlier meetings. Match their level of detail, "
                "wording and length (the content of each new meeting is different):\n" + "\n".join(shown)
                + "\nThese examples come from OTHER meetings and show STYLE only. Never reuse their "
                "decisions, tasks or facts. Every item you write must come from THIS transcript, with "
                "its own quote copied word for word; leave out any item you cannot support with a quote.")
        return "\n\n".join(parts)
