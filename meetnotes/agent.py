"""Plan-then-write meeting notes agent.

Step 1 (plan): list the meeting's topics in order.
Step 2 (write): with the outline, write decisions, action items and open points,
each with an exact supporting quote. Learned rules and approved examples
from memory are added to the prompt.
Step 3 (check): every quote is looked up in the transcript; items without
support are flagged (or dropped with abstain=True).
"""
from __future__ import annotations

import json

from .grounding import check_notes, drop_ungrounded, make_llm_verifier
from .memory import Memory
from .schema import Notes, parse_json

MAX_TRANSCRIPT_CHARS = 45_000  # about 11k tokens; fits num_ctx 16384 with the prompt

PLAN_SYSTEM = """You read meeting transcripts. Return JSON only: {"outline": ["topic", ...]}.
List the main topics in the order they were discussed, at most 6, each under 8 words."""

WRITE_SYSTEM = """You write meeting notes from a transcript. Return JSON only, in this shape:
{"decisions":    [{"text": "...", "quote": "..."}],
 "action_items": [{"text": "...", "owner": "...", "due": "...", "quote": "..."}],
 "open_points":  [{"text": "...", "quote": "..."}]}
Rules:
- decisions: things the group agreed on. action_items: tasks someone will do after the meeting.
  open_points: problems or questions left unresolved.
- text: one short sentence in plain English.
- quote: copy 5 to 20 consecutive words EXACTLY from the transcript that support THIS item.
  Each item needs its own quote; never reuse a quote. Do not include the "[mm:ss] A:" prefix.
  If you cannot find supporting words, leave the item out.
- owner: the speaker letter (A, B, C or D) or role named for the task, or "team". due: as said, else "".
- Do not invent anything that is not in the transcript."""


def _clip(transcript: str) -> str:
    if len(transcript) <= MAX_TRANSCRIPT_CHARS:
        return transcript
    return transcript[:MAX_TRANSCRIPT_CHARS] + "\n[transcript cut for length]"


def plan(client, transcript: str) -> list[str]:
    raw = client.chat(PLAN_SYSTEM, "Transcript:\n" + _clip(transcript))
    try:
        return [str(t) for t in parse_json(raw).get("outline", [])][:6]
    except (ValueError, json.JSONDecodeError):
        return []


def write(client, transcript: str, outline: list[str], memory: Memory | None = None, retries: int = 1) -> Notes:
    user = "Outline of the meeting:\n" + "\n".join(f"{i + 1}. {t}" for i, t in enumerate(outline))
    learned = memory.prompt_block() if memory else ""
    if learned:
        user += "\n\n" + learned
    user += "\n\nTranscript:\n" + _clip(transcript)
    last_error = None
    for _ in range(retries + 1):
        raw = client.chat(WRITE_SYSTEM, user)
        try:
            notes = Notes.from_dict(parse_json(raw))
            notes.outline = outline
            return notes
        except (ValueError, json.JSONDecodeError) as e:
            last_error = e
    raise ValueError(f"model did not return valid JSON: {last_error}")


def generate_notes(client, transcript: str, memory: Memory | None = None, abstain: bool = False,
                   log=lambda msg: None) -> Notes:
    log("  1/3 planning the outline...")
    outline = plan(client, transcript)
    log(f"  2/3 writing the notes ({len(outline)} topics)...")
    notes = write(client, transcript, outline, memory)
    log("  3/3 checking quotes against the transcript")
    notes = check_notes(notes, transcript, verifier=make_llm_verifier(client))
    return drop_ungrounded(notes) if abstain else notes
