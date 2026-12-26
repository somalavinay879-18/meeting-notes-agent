"""Check that every note item is backed by a real quote from the transcript."""
from __future__ import annotations

import re

from .schema import Notes

MIN_QUOTE_WORDS = 3
FUZZY_THRESHOLD = 0.8  # share of quote words found in order in one window of the transcript


def normalise(text: str) -> list[str]:
    text = re.sub(r"\[\d+:\d+\]\s*[A-Z]:", " ", text)  # drop "[mm:ss] A:" prefixes
    return re.findall(r"[a-z0-9']+", text.lower())


def quote_in_transcript(quote: str, transcript_words: list[str]) -> bool:
    q = normalise(quote)
    if len(q) < MIN_QUOTE_WORDS:
        return False
    n = len(q)
    joined = " ".join(transcript_words)
    if " ".join(q) in joined:
        return True
    # Fuzzy: models often drop a filler word ("um", "uh") or merge turns.
    need = FUZZY_THRESHOLD * n
    window = n + 4
    for i in range(0, max(1, len(transcript_words) - n + 1)):
        chunk = transcript_words[i:i + window]
        j = hits = 0
        for w in chunk:
            if j < n and w == q[j]:
                hits += 1
                j += 1
            elif j < n and j + 1 < n and w == q[j + 1]:
                hits += 1
                j += 2
        if hits >= need:
            return True
    return False


def check_notes(notes: Notes, transcript: str) -> Notes:
    words = normalise(transcript)
    for _, item in notes.items():
        item.grounded = quote_in_transcript(item.quote, words)
    return notes


def drop_ungrounded(notes: Notes) -> Notes:
    """Abstain: keep only items whose quote was found."""
    for cat in ("decisions", "action_items", "open_points"):
        setattr(notes, cat, [i for i in getattr(notes, cat) if i.grounded])
    return notes
