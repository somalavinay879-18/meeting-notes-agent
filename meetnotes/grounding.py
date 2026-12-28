"""Check that every note item is backed by a real quote from the transcript."""
from __future__ import annotations

import re

from .schema import Notes

MIN_QUOTE_WORDS = 3
MAX_QUOTE_WORDS = 60   # a whole monologue is not evidence for one item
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


VERIFY_SYSTEM = """You check meeting notes against evidence. Return JSON only: {"supported": true} or {"supported": false}.
supported = true only if the quote, read on its own, clearly backs the note (a paraphrase is fine).
If the quote is about something else or only loosely related, answer false."""


def make_llm_verifier(client):
    """Second-stage check: ask the model whether a quote supports a note (yes/no)."""
    import json

    def verify(text: str, quote: str) -> bool:
        raw = client.chat(VERIFY_SYSTEM, f"Note: {text}\nQuote: {quote}")
        try:
            start, end = raw.find("{"), raw.rfind("}")
            return bool(json.loads(raw[start:end + 1]).get("supported", False))
        except (ValueError, json.JSONDecodeError):
            return False
    return verify


def check_notes(notes: Notes, transcript: str, verifier=None) -> Notes:
    """An item is grounded when its quote
      1. is in the transcript (exact or fuzzy),
      2. is not a whole monologue (<= MAX_QUOTE_WORDS),
      3. is not already used by another item, and
      4. supports the item: shares a content word with it, or, failing that,
         the verifier (an LLM yes/no check) accepts it as a paraphrase.
    Each item records how it passed or why it failed in `check`."""
    words = normalise(transcript)
    used: set[str] = set()
    for _, item in notes.items():
        q = " ".join(normalise(item.quote))
        if not quote_in_transcript(item.quote, words):
            item.grounded, item.check = False, "quote not in transcript"
        elif len(q.split()) > MAX_QUOTE_WORDS:
            item.grounded, item.check = False, "quote too long"
        elif q in used:
            item.grounded, item.check = False, "quote reused"
        elif quote_supports(item.text, item.quote):
            item.grounded, item.check = True, "shared words"
        elif verifier is not None and verifier(item.text, item.quote):
            item.grounded, item.check = True, "verified paraphrase"
        else:
            item.grounded, item.check = False, "quote does not support item"
        if item.grounded:
            used.add(q)
    return notes


def drop_ungrounded(notes: Notes) -> Notes:
    """Abstain: keep only items whose quote was found."""
    for cat in ("decisions", "action_items", "open_points"):
        setattr(notes, cat, [i for i in getattr(notes, cat) if i.grounded])
    return notes
