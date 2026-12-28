import json
from pathlib import Path

import pytest

from meetnotes.agent import generate_notes
from meetnotes.ami import list_meetings, load_meeting
from meetnotes.evaluate import Matcher, score, token_f1
from meetnotes.grounding import check_notes, normalise, quote_in_transcript
from meetnotes.llm import MockClient
from meetnotes.memory import Memory
from meetnotes.run import main
from meetnotes.schema import Item, Notes, parse_json

AMI = Path(__file__).parent / "fixtures" / "ami"


# --- loading -------------------------------------------------------------

def test_lists_only_meetings_with_summary():
    assert list_meetings(AMI) == ["TS9001a", "TS9001b"]
    assert list_meetings(str(AMI)) == ["TS9001a", "TS9001b"]  # plain string path works too


def test_transcript_orders_turns_and_joins_punctuation():
    m = load_meeting(AMI, "TS9001a")
    assert [t.speaker for t in m.turns] == ["A", "B", "C", "A", "D", "B"]
    assert m.turns[0].text == "Okay, let's start. Today we choose the remote control battery."
    assert m.transcript().splitlines()[4].startswith("[00:19] D: I'll check the price")


def test_backchannel_does_not_split_sentence_and_punctuation_stays_attached(tmp_path):
    words, abss = tmp_path / "words", tmp_path / "abstractive"
    words.mkdir(); abss.mkdir()
    ns = 'xmlns:nite="http://nite.sourceforge.net/"'
    def w(spk, items):
        body = "".join(f'<w starttime="{t}" endtime="{t}"{" punc=\'true\'" if p else ""}>{x}</w>' for t, x, p in items)
        (words / f"X1.{spk}.words.xml").write_text(f"<nite:root {ns}>{body}</nite:root>")
    # B speaks one sentence; D says "Mm-hmm" in the middle; B's full stop comes slightly late.
    w("B", [(1.0, "Do", 0), (1.3, "you", 0), (1.6, "agree", 0), (1.9, "?", 1)])
    w("D", [(1.4, "Mm-hmm", 0), (1.5, ".", 1)])
    (abss / "X1.abssumm.xml").write_text(f"<nite:root {ns}><decisions/></nite:root>")
    turns = load_meeting(tmp_path, "X1").turns
    assert [(t.speaker, t.text) for t in turns] == [("B", "Do you agree?"), ("D", "Mm-hmm.")]


def test_reference_maps_sections_to_categories():
    ref = load_meeting(AMI, "TS9001a").reference
    assert len(ref["decisions"]) == len(ref["action_items"]) == len(ref["open_points"]) == 1
    assert "rechargeable" in ref["decisions"][0]


# --- schema --------------------------------------------------------------

def test_parse_json_tolerates_fences_and_text():
    assert parse_json('Sure!\n```json\n{"decisions": []}\n```') == {"decisions": []}
    with pytest.raises(ValueError):
        parse_json("no json here")


def test_notes_from_dict_skips_empty_and_accepts_strings():
    n = Notes.from_dict({"decisions": ["Use rubber", {"text": ""}, {"text": "Yellow", "quote": "in yellow"}]})
    assert [i.text for i in n.decisions] == ["Use rubber", "Yellow"]


# --- grounding -----------------------------------------------------------

def test_exact_and_fuzzy_quotes_found_invented_not():
    words = normalise(load_meeting(AMI, "TS9001a").transcript())
    assert quote_in_transcript("we decided to use a rechargeable battery", words)
    assert quote_in_transcript("we decided to use rechargeable battery", words)  # one word dropped
    assert not quote_in_transcript("we decided to use solar panels on the case", words)
    assert not quote_in_transcript("battery", words)  # too short to count as evidence


def test_speaker_prefix_in_quote_is_ignored():
    words = normalise(load_meeting(AMI, "TS9001a").transcript())
    assert quote_in_transcript("[00:19] D: I'll check the price of the docking station", words)


def test_check_notes_flags_each_item():
    m = load_meeting(AMI, "TS9001a")
    notes = Notes(decisions=[Item("Rechargeable battery chosen", quote="we decided to use a rechargeable battery"),
                             Item("made up", quote="the CEO approved a solar version")])
    check_notes(notes, m.transcript())
    assert [i.grounded for i in notes.decisions] == [True, False]


def test_real_but_unrelated_quote_is_not_grounded():
    # Found on AMI ES2004a: one off-topic quote attached to every item passed an existence check.
    m = load_meeting(AMI, "TS9001a")
    notes = Notes(decisions=[
        Item("The case will be yellow", quote="Today we choose the remote control battery"),  # no shared content
        Item("Use a rechargeable battery", quote="we decided to use a rechargeable battery"),
        Item("Docking station included", quote="we decided to use a rechargeable battery"),    # quote reused
    ])
    check_notes(notes, m.transcript())
    assert [i.grounded for i in notes.decisions] == [False, True, False]


def test_paraphrase_passes_only_with_verifier_and_reason_is_recorded():
    m = load_meeting(AMI, "TS9001b")
    def notes():  # no shared content word between item and quote
        return Notes(decisions=[Item("Yellow prototype housing chosen", quote="So we agreed on a rubber case in yellow")],
                     open_points=[Item("Elderly comfort unclear", quote="I'm not sure the rubber feels good")])
    plain = check_notes(notes(), m.transcript())
    assert [i.check for _, i in plain.items()] == ["shared words", "quote does not support item"]
    yes_for_agreed = lambda text, quote: "agreed" in quote
    n = Notes(decisions=[Item("Prototype housing chosen", quote="So we agreed on a rubber case in yellow")])
    checked = check_notes(n, m.transcript(), verifier=yes_for_agreed)
    assert checked.decisions[0].grounded and checked.decisions[0].check == "verified paraphrase"


def test_failure_reasons():
    m = load_meeting(AMI, "TS9001a")
    n = Notes(decisions=[Item("Solar power", quote="we will use solar panels on every remote"),
                         Item("Rechargeable battery", quote="we decided to use a rechargeable battery"),
                         Item("Battery again", quote="we decided to use a rechargeable battery")])
    assert [i.check for _, i in check_notes(n, m.transcript()).items()] == [
        "quote not in transcript", "shared words", "quote reused"]


def test_recheck_command(tmp_path, capsys):
    main(["eval", "--ami", str(AMI), "--mock", "--out", str(tmp_path)])
    main(["recheck", "--notes", str(tmp_path / "notes"), "--ami", str(AMI), "--mock", "--verify"])
    out = capsys.readouterr().out
    assert "Grounded:" in out and "[with LLM verifier]" in out


def test_template_owner_is_dropped():
    n = Notes.from_dict({"action_items": [{"text": "Draw it", "owner": "A|B|C|D|team"},
                                          {"text": "Price it", "owner": "D"}]})
    assert [i.owner for i in n.action_items] == ["", "D"]


# --- evaluation ----------------------------------------------------------

def test_token_f1_ignores_stopwords():
    assert token_f1("It will be a rubber case", "rubber case") == 1.0
    assert token_f1("rubber case", "solar battery") == 0.0


def test_score_counts_edits():
    ref = {"decisions": ["Use a yellow rubber case."], "action_items": ["Draw the prototype."], "open_points": []}
    notes = Notes(decisions=[Item("Rubber case in yellow")], open_points=[Item("Lunch was late")])
    row = score(notes, ref, Matcher("token"))
    assert row["decisions_f1"] == 1.0
    assert row["edits"] == 2  # delete "Lunch was late", add "Draw the prototype"


# --- agent and memory ----------------------------------------------------

def test_generate_notes_end_to_end_with_mock():
    m = load_meeting(AMI, "TS9001a")
    notes = generate_notes(MockClient(), m.transcript())
    assert notes.outline and notes.decisions and notes.action_items and notes.open_points
    assert all(i.grounded for _, i in notes.items())
    assert notes.action_items[0].owner == "D"


def test_memory_reaches_the_prompt_and_persists(tmp_path):
    mem = Memory.load(tmp_path / "memory.json")
    assert mem.prompt_block() == ""
    mem.add_rule("Name owners by role")
    mem.add_correction("TS9001a", {}, {"decisions": ["Rechargeable battery"]})
    again = Memory.load(tmp_path / "memory.json")
    block = again.prompt_block()
    assert "Name owners by role" in block and "Rechargeable battery" in block
    assert "word for word" in block and "Never reuse their" in block  # examples never relax the quote rule


def test_cli_curve_writes_results(tmp_path):
    main(["curve", "--ami", str(AMI), "--mock", "--out", str(tmp_path)])
    summary = json.loads((tmp_path / "curve_summary.json").read_text())
    assert set(summary) == {"without_memory", "with_memory", "meetings_compared"}
    assert summary["meetings_compared"] == ["TS9001a", "TS9001b"]
    assert (tmp_path / "curve_notes" / "with_memory" / "TS9001b.json").exists()
    assert (tmp_path / "curve.csv").read_text().count("\n") == 5  # header + 2 meetings x 2 modes


def test_failed_meeting_is_skipped_not_fatal(tmp_path, monkeypatch):
    import meetnotes.run as run

    class Flaky(MockClient):
        def chat(self, system, user):
            if "TS9001a" in user or "battery" in user:
                raise RuntimeError("Ollama error 500")
            return super().chat(system, user)

    monkeypatch.setattr(run, "make_client", lambda args: Flaky())
    main(["eval", "--ami", str(AMI), "--out", str(tmp_path)])
    rows = (tmp_path / "eval.csv").read_text().splitlines()
    assert len(rows) == 2 and rows[1].startswith("TS9001b")  # first meeting failed, second still ran


def test_max_chars_leaves_out_long_meetings(tmp_path, capsys):
    main(["eval", "--ami", str(AMI), "--mock", "--max-chars", "400", "--out", str(tmp_path)])
    assert "Left out as too long for --max-chars: TS9001a" in capsys.readouterr().out
    assert (tmp_path / "eval.csv").read_text().count("TS9001b") == 1
