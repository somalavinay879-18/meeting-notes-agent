"""The notes format the agent must return, and a strict parser for it."""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field

CATEGORIES = ("decisions", "action_items", "open_points")


@dataclass
class Item:
    text: str
    quote: str = ""          # exact words from the transcript that support the item
    owner: str = ""          # action items only: speaker letter or "team"
    due: str = ""            # action items only: as said in the meeting, e.g. "next meeting"
    grounded: bool | None = None  # set by grounding.check_notes
    check: str = ""               # how the item passed or why it failed


@dataclass
class Notes:
    outline: list[str] = field(default_factory=list)
    decisions: list[Item] = field(default_factory=list)
    action_items: list[Item] = field(default_factory=list)
    open_points: list[Item] = field(default_factory=list)

    def items(self):
        for cat in CATEGORIES:
            for item in getattr(self, cat):
                yield cat, item

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "Notes":
        notes = cls(outline=[str(t) for t in d.get("outline", []) if str(t).strip()])
        for cat in CATEGORIES:
            for raw in d.get(cat, []) or []:
                if isinstance(raw, str):
                    raw = {"text": raw}
                if not isinstance(raw, dict) or not str(raw.get("text", "")).strip():
                    continue
                getattr(notes, cat).append(Item(
                    text=str(raw["text"]).strip(),
                    quote=str(raw.get("quote", "") or "").strip(),
                    owner=_clean_owner(raw.get("owner", "")),
                    due=str(raw.get("due", "") or "").strip(),
                ))
        return notes


def _clean_owner(value) -> str:
    """Keep a real owner; drop template text the model copied, like "A|B|C|D|team"."""
    v = str(value or "").strip()
    return "" if "|" in v else v


def parse_json(text: str) -> dict:
    """Parse model output; tolerates code fences and text around the JSON object."""
    text = text.strip()
    if text.startswith("```"):
        text = text.strip("`")
        text = text[text.find("\n") + 1:] if "\n" in text else text
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end == -1:
        raise ValueError("model output contains no JSON object")
    return json.loads(text[start:end + 1])
