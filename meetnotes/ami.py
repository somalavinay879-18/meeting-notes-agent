"""Load meetings from the AMI Meeting Corpus manual annotations (v1.6.2).

Expected layout after unzipping ami_public_manual_1.6.2.zip into data/ami/:
    data/ami/words/ES2002a.A.words.xml        one file per speaker
    data/ami/abstractive/ES2002a.abssumm.xml  human summary with
                                               <abstract>, <actions>, <decisions>, <problems>

Only meetings that have an abstractive summary are loaded, because the
summary is the reference we evaluate against.
"""
from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path

NITE = "{http://nite.sourceforge.net/}"
TURN_GAP_SECONDS = 2.0  # a longer pause by the same speaker starts a new segment


@dataclass
class Turn:
    speaker: str
    start: float
    text: str


@dataclass
class Meeting:
    meeting_id: str
    turns: list[Turn]
    reference: dict[str, list[str]] = field(default_factory=dict)

    def transcript(self) -> str:
        """Readable transcript: one line per turn, "[mm:ss] A: text"."""
        lines = []
        for t in self.turns:
            m, s = divmod(int(t.start), 60)
            lines.append(f"[{m:02d}:{s:02d}] {t.speaker}: {t.text}")
        return "\n".join(lines)


def _read_words(path: Path) -> list[tuple[float, str, bool]]:
    """Return (start time, token, is_punctuation) for each word in one speaker file."""
    out = []
    for el in ET.parse(path).getroot():
        if el.tag != "w" or el.text is None:
            continue  # skips <vocalsound>, <disfmarker>, <gap> ...
        start = el.get("starttime")
        if start is None:
            continue
        out.append((float(start), el.text.strip(), el.get("punc") == "true"))
    return out


def _join(tokens: list[tuple[str, bool]]) -> str:
    text = ""
    for tok, punc in tokens:
        text += tok if punc or not text else " " + tok
    return text


def _speaker_segments(words: list[tuple[float, str, bool]], speaker: str) -> list[Turn]:
    """One speaker's words -> segments, split where that speaker pauses.

    Punctuation is attached to the word before it, so it never becomes its own line.
    """
    segments: list[Turn] = []
    cur: list[tuple[str, bool]] = []
    seg_start, last = 0.0, None
    for start, tok, punc in words:
        if punc:
            if cur:
                cur.append((tok, True))
            continue
        if cur and last is not None and start - last > TURN_GAP_SECONDS:
            segments.append(Turn(speaker, seg_start, _join(cur)))
            cur = []
        if not cur:
            seg_start = start
        cur.append((tok, False))
        last = start
    if cur:
        segments.append(Turn(speaker, seg_start, _join(cur)))
    return segments


def load_transcript(ami_dir: str | Path, meeting_id: str) -> list[Turn]:
    """Build each speaker's segments first, then interleave them by start time.

    Doing it per speaker keeps a sentence together when someone else says
    "mm-hmm" in the middle of it. Consecutive segments by the same speaker merge.
    """
    ami_dir = Path(ami_dir)
    segments: list[Turn] = []
    for f in sorted((ami_dir / "words").glob(f"{meeting_id}.*.words.xml")):
        speaker = f.name.split(".")[1]
        segments += _speaker_segments(sorted(_read_words(f), key=lambda w: w[0]), speaker)
    segments.sort(key=lambda t: t.start)

    turns: list[Turn] = []
    for seg in segments:
        if turns and turns[-1].speaker == seg.speaker:
            turns[-1].text += " " + seg.text
        else:
            turns.append(seg)
    return turns


def load_reference(ami_dir: str | Path, meeting_id: str) -> dict[str, list[str]]:
    """Human summary sections mapped to our note categories."""
    ami_dir = Path(ami_dir)
    root = ET.parse(ami_dir / "abstractive" / f"{meeting_id}.abssumm.xml").getroot()
    section_map = {"decisions": "decisions", "actions": "action_items", "problems": "open_points"}
    ref = {v: [] for v in section_map.values()}
    for section in root:
        key = section_map.get(section.tag)
        if key is None:
            continue
        for sent in section:
            if sent.text and sent.text.strip():
                ref[key].append(re.sub(r"\s+", " ", sent.text.strip()))
    return ref


def list_meetings(ami_dir: str | Path) -> list[str]:
    ami_dir = Path(ami_dir)
    return sorted(p.name.split(".")[0] for p in (ami_dir / "abstractive").glob("*.abssumm.xml"))


def load_meeting(ami_dir: str | Path, meeting_id: str) -> Meeting:
    ami_dir = Path(ami_dir)
    return Meeting(meeting_id, load_transcript(ami_dir, meeting_id), load_reference(ami_dir, meeting_id))
