"""Check that every note item is backed by a real quote from the transcript."""
from __future__ import annotations

import re

from .schema import Notes

MIN_QUOTE_WORDS = 3
MAX_QUOTE_WORDS = 40   # a whole paragraph is not evidence for one item
FUZZY_THRESHOLD = 0.8  # share of quote words found in order in one window of the transcript

STOP = set("""a an the and or but of to in on at for with by from is are was were be been it this that
they them their we our you your he she his her i me my so as about will would should could can do did does
also then than there here which who what when how not no yes um uh okay ok just like going gonna get got
have has had think thing things one some all any very really maybe mean know well right yeah""".split())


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


def _stems(text: str) -> set[str]:
    return {w.rstrip("s") for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in STOP and len(w) > 2}


def quote_supports(text: str, quote: str) -> bool:
    """The quote must share at least one content word with the item it is meant to support.

    Catches a real but unrelated quote attached to an item (found in testing: the model
    reused one long off-topic quote for every item, and an existence check passed it).
    """
    return bool(_stems(text) & _stems(quote))


def check_notes(notes: Notes, transcript: str) -> Notes:
    """An item is grounded when its quote is in the transcript, is short enough to be
    evidence, shares content with the item, and is not already used by another item."""
    words = normalise(transcript)
    used: set[str] = set()
    for _, item in notes.items():
        q = " ".join(normalise(item.quote))
        item.grounded = (
            quote_in_transcript(item.quote, words)
            and len(q.split()) <= MAX_QUOTE_WORDS
            and quote_supports(item.text, item.quote)
            and q not in used
        )
        if item.grounded:
            used.add(q)
    return notes


def drop_ungrounded(notes: Notes) -> Notes:
    """Abstain: keep only items whose quote was found."""
    for cat in ("decisions", "action_items", "open_points"):
        setattr(notes, cat, [i for i in getattr(notes, cat) if i.grounded])
    return notes
