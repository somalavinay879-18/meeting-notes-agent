# Meeting Notes Agent: learning from corrections

An LLM agent that turns a meeting transcript into **decisions, action items and open points**, each with an **exact quote from the transcript** as evidence, and that **learns from the corrections users make**. The project measures three things: whether the notes match what humans wrote, whether every item is supported by the transcript, and whether corrections reduce the edits needed on later meetings.

Runs fully locally with [Ollama](https://ollama.com), so no meeting data leaves the machine.

## How it works

```
transcript ──► 1. Plan:  outline of topics in order
           ──► 2. Write: decisions / action items (owner, due) / open points,
                         each with a 5–20 word quote, guided by learned rules + approved examples
           ──► 3. Check: every quote is looked up in the transcript (exact, then fuzzy);
                         unsupported items are flagged, or dropped with --abstain
           ──► 4. Review (Streamlit): the user keeps, edits or adds items and approves
           ──► 5. Learn: the approved notes are stored and shape the next meeting's notes
```

| Module | Purpose |
|---|---|
| `meetnotes/ami.py` | Builds transcripts from the AMI word-level XML and loads the human summaries |
| `meetnotes/agent.py` | Plan-then-write prompts, JSON output, retry on invalid output |
| `meetnotes/grounding.py` | Quote check against the transcript (exact or fuzzy match) |
| `meetnotes/memory.py` | Stores corrections and user rules, builds the prompt block |
| `meetnotes/evaluate.py` | Matches items to the human summary; precision, recall, F1, edits |
| `meetnotes/run.py` | `eval` and `curve` experiments, CSV, JSON and chart output |
| `app.py` | Review screen: quotes, keep/edit/add, approve |
| `meetnotes/mcp_server.py` | MCP server, so any MCP client or agent can request notes and send back approvals |

## Data

[AMI Meeting Corpus](https://groups.inf.ed.ac.uk/ami/corpus/) manual annotations (CC BY 4.0). Scenario meetings come with a human abstractive summary split into *decisions*, *actions* and *problems*, which serve as the reference for decisions, action items and open points. Speakers are anonymised as A–D.

The tests use two small synthetic meetings in the same file format (`tests/fixtures/ami`), so CI needs neither the corpus nor a model.

## Evaluation

| Metric | Meaning |
|---|---|
| Precision / recall / F1 | Generated items matched to human-summary items of the same category (content-word overlap, or embeddings with `--match embed`) |
| Grounded rate | Share of items backed by their quote: the quote is in the transcript, at most 60 words, used once, and shares a content word with the item, or an LLM verifier confirms it as a paraphrase |
| Edits | Items a user would delete (no match) plus items they would add (missed) |
| Seconds, tokens | Cost per meeting, from Ollama's own counters |

**Learning-from-corrections experiment (`curve`).** The same meetings run twice, in the same order. *Without memory*, each meeting is written from scratch. *With memory*, after each meeting the human summary is stored as the user's corrected version and shown to the agent for the next meeting. If learning from corrections works, edits fall faster with memory. The corrections are simulated with AMI's human summaries, not collected from live users.

## Results

qwen2.5:7b via Ollama on a MacBook, 7 AMI scenario meetings (ES2002a–b, ES2003a–d, ES2004a), December 2026. Meetings over 40,000 characters were left out to fit laptop memory. All runs are in `results/run1`–`run3`.

**Key finding: learning from corrections lowered the edits needed, but a strict grounding check showed it also made the notes less faithful to the meeting.**

| Run 2, no items dropped | Precision | Recall | F1 | Edits / meeting | Supported items* |
|---|---|---|---|---|---|
| Without memory | 0.35 | 0.31 | 0.31 | 11.4 | **69%** |
| With memory | 0.50 | 0.31 | 0.37 | 9.6 (−16%) | **31%** |

| Run 3, unsupported items dropped | Precision | Recall | F1 | Edits / meeting |
|---|---|---|---|---|
| Without memory | 0.46 | 0.12 | 0.17 | 9.6 |
| With memory | 0.51 | 0.16 | 0.23 | 8.1 (−15%) |

\* Re-checked with `python -m meetnotes.run recheck --verify` (two-step check). Run 3 used the earlier word-only check, so its notes were filtered more strictly.

What the numbers show:

1. **A simple grounding check is not enough.** Checking only that a quote exists in the transcript reported 95% of items as supported. The two-step check found 69%: some quotes were not in the transcript (changed by the model), others were real but about something else. One meeting (ES2004a) had the same off-topic quote attached to every item.
2. **Learning from corrections helps style, but hurts grounding.** Shown approved notes from earlier meetings, the model wrote notes closer to what humans write (precision 0.35 → 0.50, 16% fewer edits), but often reused their content or quoted whole monologues: supported items fell from 69% to 31%.
3. **With unsupported items dropped, memory still cut edits by 15%**, at the cost of recall: the strict filter also removes some correct items.
4. **The LLM verifier is conservative:** of 12 items that failed the word check, it accepted 2 paraphrases (e.g. "transmission method" backed by "infra-red").

![Edits per meeting with and without memory (run 2)](results/run2/curve.png)

## Run it

```bash
pip install -r requirements.txt
bash scripts/download_ami.sh                 # about 23 MB into data/ami/
ollama pull qwen2.5:7b                       # local model

python -m meetnotes.run eval  --n 10         # results/eval.csv, eval_summary.json, notes/*.json
python -m meetnotes.run eval  --n 10 --abstain
python -m meetnotes.run curve --n 7          # results/curve.csv, curve_summary.json, curve.png, curve_notes/
python -m meetnotes.run curve --n 7 --abstain   # same, dropping unsupported items
python -m meetnotes.run recheck --notes results/run2/curve_notes/with_memory --verify   # re-check saved notes
streamlit run app.py                         # review screen

python -m pytest -q                          # 26 tests, no model needed
python -m meetnotes.run curve --ami tests/fixtures/ami --mock   # pipeline smoke test
```

## Use it from any agent (MCP)

The agent runs as an [MCP](https://modelcontextprotocol.io) server, so Claude Desktop, Cursor or another agent can call it as tools:

| Tool | What it does |
|---|---|
| `generate_meeting_notes` | Transcript → decisions, action items, open points, each with a source quote; unsupported items dropped |
| `approve_notes` | Stores the notes a person approved, so later notes follow their style |
| `add_rule` / `get_learned_style` | Standing rules and what the agent has learned |
| `list_ami_meetings` / `get_ami_transcript` | Demo data from the AMI corpus |

The server only proposes notes; a person approves them. Claude Desktop config (`claude_desktop_config.json`), with your own paths (`which python` shows the Python to use):

```json
{
  "mcpServers": {
    "meeting-notes": {
      "command": "/path/to/python",
      "args": ["-m", "meetnotes.mcp_server"],
      "env": {
        "PYTHONPATH": "/path/to/meeting-notes-agent",
        "MEETNOTES_MEMORY": "/path/to/meeting-notes-agent/data/memory.json",
        "MEETNOTES_AMI": "/path/to/meeting-notes-agent/data/ami"
      }
    }
  }
}
```

Set `MEETNOTES_MOCK=1` to try it without Ollama. The tests run the server through a real MCP client session.

## Limitations

- Matching against abstractive human summaries is approximate: a correct item worded differently can count as a miss. `--match embed` reduces this; a sample of matches should be checked by hand.
- 7 meetings is a small sample; differences of one or two edits per meeting can be noise.
- Corrections in the curve experiment are simulated, so the curve shows whether the agent adapts to a consistent style, not how real users edit.
- Long meetings are cut at about 11k tokens; chunking by topic would remove that limit.
- AMI meetings are role-played design meetings in English; results may differ for real project meetings or German.

## Next steps

- Learn from corrections without copying content: show approved notes together with their own quotes, or learn only rules (wording, length, owners) instead of whole notes; then re-measure supported items.
- Chunk long meetings by outline topic and merge the notes.
- Compare a second local model and a hosted model on the same meetings.
