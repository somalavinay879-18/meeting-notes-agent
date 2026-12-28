"""Command line: evaluate the agent and run the learning-from-corrections experiment.

    python -m meetnotes.run eval  --ami data/ami --n 10
    python -m meetnotes.run curve --ami data/ami --n 12
    python -m meetnotes.run curve --ami tests/fixtures/ami --mock   # smoke test, no model

curve runs the same meetings twice, in the same order:
  without memory: each meeting is written from scratch;
  with memory:    after each meeting, the human summary is stored as the user's
                  corrected version and shown to the agent for the next meeting.
If learning from corrections works, edits per meeting fall faster with memory.
The corrections are simulated with AMI's human summaries, not live users.
"""
from __future__ import annotations

import argparse
import csv
import json
import statistics
from pathlib import Path

from .agent import generate_notes
from .ami import list_meetings, load_meeting
from .evaluate import Matcher, score
from .grounding import drop_ungrounded
from .llm import MockClient, OllamaClient
from .memory import Memory


def make_client(args):
    return MockClient() if args.mock else OllamaClient(model=args.model, host=args.host)


def run_one(client, meeting, matcher, memory=None, abstain=False):
    before = len(client.calls)
    print(f"{meeting.meeting_id}: {len(meeting.turns)} turns", flush=True)
    notes = generate_notes(client, meeting.transcript(), memory,
                           log=lambda msg: print(msg, flush=True))
    items = [i for _, i in notes.items()]
    grounded_before = round(sum(bool(i.grounded) for i in items) / len(items), 3) if items else None
    dropped = 0
    if abstain:
        dropped = sum(not i.grounded for i in items)
        notes = drop_ungrounded(notes)
    calls = client.calls[before:]
    row = {"meeting": meeting.meeting_id, **score(notes, meeting.reference, matcher)}
    row["grounded_rate"] = grounded_before  # share of generated items that were supported
    row["dropped_unsupported"] = dropped
    row["seconds"] = round(sum(c["seconds"] for c in calls), 1)
    row["prompt_tokens"] = sum(c["prompt_tokens"] for c in calls)
    row["output_tokens"] = sum(c["output_tokens"] for c in calls)
    return notes, row


def select_meetings(args) -> list:
    """Load the first n meetings, leaving out transcripts longer than --max-chars."""
    out, skipped = [], []
    for mid in list_meetings(Path(args.ami)):
        if len(out) == args.n:
            break
        m = load_meeting(Path(args.ami), mid)
        if args.max_chars and len(m.transcript()) > args.max_chars:
            skipped.append(f"{mid} ({len(m.transcript()):,} chars)")
            continue
        out.append(m)
    if skipped:
        print("Left out as too long for --max-chars:", ", ".join(skipped))
    return out


def safe_run(client, meeting, matcher, memory=None, abstain=False):
    """run_one, but a failed meeting is reported and skipped instead of ending the run."""
    try:
        return run_one(client, meeting, matcher, memory, abstain)
    except Exception as e:  # model or server error on one meeting
        print(f"{meeting.meeting_id}: FAILED, skipped ({e})", flush=True)
        return None, None


def write_csv(rows, path: Path):
    if not rows:
        raise SystemExit("No meeting finished, so there are no results to write.")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def summarise(rows, keys=("precision", "recall", "f1", "edits", "grounded_rate", "seconds")):
    out = {}
    for k in keys:
        vals = [r[k] for r in rows if r.get(k) is not None]
        out[k] = round(statistics.mean(vals), 3) if vals else None
    return out


def cmd_eval(args):
    client, matcher = make_client(args), Matcher(args.match)
    rows, out = [], Path(args.out)
    for meeting in select_meetings(args):
        mid = meeting.meeting_id
        notes, row = safe_run(client, meeting, matcher, abstain=args.abstain)
        if row is None:
            continue
        rows.append(row)
        (out / "notes").mkdir(parents=True, exist_ok=True)
        (out / "notes" / f"{mid}.json").write_text(json.dumps(notes.to_dict(), indent=2), encoding="utf-8")
        print(f"{mid}: F1 {row['f1']:.2f}  edits {row['edits']}  grounded {row['grounded_rate']}  {row['seconds']}s")
    write_csv(rows, out / "eval.csv")
    summary = {"model": "mock" if args.mock else args.model, "match": args.match,
               "abstain": args.abstain, "meetings": len(rows), **summarise(rows)}
    (out / "eval_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


def cmd_curve(args):
    matcher = Matcher(args.match)
    meetings = select_meetings(args)
    rows = []
    for mode in ("without_memory", "with_memory"):
        client = make_client(args)
        memory = Memory() if mode == "with_memory" else None
        for step, meeting in enumerate(meetings, start=1):
            notes, row = safe_run(client, meeting, matcher, memory, abstain=args.abstain)
            if row is None:
                continue
            rows.append({"mode": mode, "step": step, **row})
            notes_dir = Path(args.out) / "curve_notes" / mode
            notes_dir.mkdir(parents=True, exist_ok=True)
            (notes_dir / f"{meeting.meeting_id}.json").write_text(
                json.dumps(notes.to_dict(), indent=2), encoding="utf-8")
            print(f"{mode:15s} {step:2d} {meeting.meeting_id}: edits {row['edits']}  F1 {row['f1']:.2f}")
            if memory is not None:  # simulated user correction: the human summary
                memory.add_correction(meeting.meeting_id, notes.to_dict(), meeting.reference)
    out = Path(args.out)
    write_csv(rows, out / "curve.csv")
    # Compare only meetings that finished in both runs, so a skipped meeting can't bias the result.
    done = [{r["meeting"] for r in rows if r["mode"] == m} for m in ("without_memory", "with_memory")]
    both = done[0] & done[1]
    dropped = sorted((done[0] | done[1]) - both)
    if dropped:
        print("Not in the comparison (finished in only one run):", ", ".join(dropped))
    summary = {m: summarise([r for r in rows if r["mode"] == m and r["meeting"] in both])
               for m in ("without_memory", "with_memory")}
    summary["meetings_compared"] = sorted(both)
    (out / "curve_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    try:
        plot_curve(rows, out / "curve.png")
    except ImportError:
        print("matplotlib not installed: skipped curve.png")


def plot_curve(rows, path: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 4))
    for mode, colour, label in (("without_memory", "#9aa0a6", "Without memory"),
                                ("with_memory", "#1a73e8", "With corrections memory")):
        both = {r["meeting"] for r in rows if r["mode"] == "without_memory"} & \
               {r["meeting"] for r in rows if r["mode"] == "with_memory"}
        pts = [(r["step"], r["edits"]) for r in rows if r["mode"] == mode and r["meeting"] in both]
        ax.plot([p[0] for p in pts], [p[1] for p in pts], marker="o", color=colour, label=label)
    ax.set_xlabel("Meeting number (in order)")
    ax.set_ylabel("Edits needed (items deleted + added)")
    ax.set_title("Does the agent learn from corrections?")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)


def cmd_recheck(args):
    """Re-check saved notes with the current grounding rules (no generation needed)."""
    from collections import Counter
    from .grounding import check_notes, make_llm_verifier
    from .schema import Notes
    verifier = make_llm_verifier(make_client(args)) if args.verify else None
    reasons, rows = Counter(), []
    for f in sorted(Path(args.notes).glob("*.json")):
        meeting = load_meeting(Path(args.ami), f.stem)
        notes = check_notes(Notes.from_dict(json.loads(f.read_text(encoding="utf-8"))),
                            meeting.transcript(), verifier=verifier)
        items = [i for _, i in notes.items()]
        reasons.update(i.check for i in items)
        rows.append((f.stem, sum(i.grounded for i in items), len(items)))
        print(f"{f.stem}: {rows[-1][1]}/{rows[-1][2]} grounded", flush=True)
    total = sum(r[2] for r in rows)
    print(f"\nGrounded: {sum(r[1] for r in rows)}/{total} items "
          f"({sum(r[1] for r in rows) / max(total, 1):.0%})" + ("  [with LLM verifier]" if args.verify else ""))
    for reason, n in reasons.most_common():
        print(f"  {reason:30s} {n}")


def main(argv=None):
    p = argparse.ArgumentParser(prog="meetnotes")
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("eval", "curve"):
        s = sub.add_parser(name)
        s.add_argument("--ami", default="data/ami")
        s.add_argument("--n", type=int, default=10)
        s.add_argument("--model", default="qwen2.5:7b")
        s.add_argument("--host", default="http://localhost:11434")
        s.add_argument("--match", choices=["token", "embed"], default="token")
        s.add_argument("--out", default="results")
        s.add_argument("--mock", action="store_true", help="no model; tests the pipeline")
        s.add_argument("--max-chars", type=int, default=40000,
                       help="leave out longer transcripts (0 = keep all); long ones can exhaust memory on a laptop")
        s.add_argument("--abstain", action="store_true", help="drop items without a supporting quote")
    r = sub.add_parser("recheck", help="re-check saved notes with the current grounding rules")
    r.add_argument("--notes", required=True, help="folder of saved notes, e.g. results/run2/curve_notes/without_memory")
    r.add_argument("--ami", default="data/ami")
    r.add_argument("--verify", action="store_true", help="also ask the model about paraphrased quotes")
    r.add_argument("--model", default="qwen2.5:7b")
    r.add_argument("--host", default="http://localhost:11434")
    r.add_argument("--mock", action="store_true")
    args = p.parse_args(argv)
    {"eval": cmd_eval, "curve": cmd_curve, "recheck": cmd_recheck}[args.cmd](args)


if __name__ == "__main__":
    main()
