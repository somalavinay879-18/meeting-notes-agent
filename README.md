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

## Data

[AMI Meeting Corpus](https://groups.inf.ed.ac.uk/ami/corpus/) manual annotations (CC BY 4.0). Scenario meetings come with a human abstractive summary split into *decisions*, *actions* and *problems*, which serve as the reference for decisions, action items and open points. Speakers are anonymised as A–D.

The tests use two small synthetic meetings in the same file format (`tests/fixtures/ami`), so CI needs neither the corpus nor a model.

## Evaluation

| Metric | Meaning |
|---|---|
| Precision / recall / F1 | Generated items matched to human-summary items of the same category (content-word overlap, or embeddings with `--match embed`) |
| Grounded rate | Share of items whose quote is found in the transcript |
| Edits | Items a user would delete (no match) plus items they would add (missed) |
| Seconds, tokens | Cost per meeting, from Ollama's own counters |

**Learning-from-corrections experiment (`curve`).** The same meetings run twice, in the same order. *Without memory*, each meeting is written from scratch. *With memory*, after each meeting the human summary is stored as the user's corrected version and shown to the agent for the next meeting. If learning from corrections works, edits fall faster with memory. The corrections are simulated with AMI's human summaries, not collected from live users.

## Results

*Fill in after running on AMI (model, number of meetings, date).*

| Setting | Precision | Recall | F1 | Grounded | Edits / meeting | s / meeting |
|---|---|---|---|---|---|---|
| qwen2.5:7b, no memory | | | | | | |
| qwen2.5:7b, with memory | | | | | | |
| qwen2.5:7b, abstain | | | | | | |

![Edits per meeting with and without memory](results/curve.png)

## Run it

```bash
pip install -r requirements.txt
bash scripts/download_ami.sh                 # about 23 MB into data/ami/
ollama pull qwen2.5:7b                       # local model

python -m meetnotes.run eval  --n 10         # results/eval.csv, eval_summary.json, notes/*.json
python -m meetnotes.run eval  --n 10 --abstain
python -m meetnotes.run curve --n 12         # results/curve.csv, curve_summary.json, curve.png
streamlit run app.py                         # review screen

python -m pytest -q                          # 13 tests, no model needed
python -m meetnotes.run curve --ami tests/fixtures/ami --mock   # pipeline smoke test
```

## Limitations

- Matching against abstractive human summaries is approximate: a correct item worded differently can count as a miss. `--match embed` reduces this; a sample of matches should be checked by hand.
- Corrections in the curve experiment are simulated, so the curve shows whether the agent adapts to a consistent style, not how real users edit.
- Long meetings are cut at about 11k tokens; chunking by topic would remove that limit.
- AMI meetings are role-played design meetings in English; results may differ for real project meetings or German.

## Next steps

- Chunk long meetings by outline topic and merge the notes.
- Expose the agent as an MCP server so other AI tools can request notes.
- Compare a second local model and a hosted model on the same meetings.
