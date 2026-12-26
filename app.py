"""Review screen: generate notes, check each quote, correct, approve.

    streamlit run app.py

Approved corrections are saved to the memory file and shape the next meeting's notes.
"""
from pathlib import Path

import pandas as pd
import streamlit as st

from meetnotes.agent import generate_notes
from meetnotes.ami import list_meetings, load_meeting
from meetnotes.llm import MockClient, OllamaClient
from meetnotes.memory import Memory
from meetnotes.schema import CATEGORIES

LABELS = {"decisions": "Decisions", "action_items": "Action items", "open_points": "Open points"}
COLUMNS = {"decisions": ["keep", "text", "quote", "grounded"],
           "action_items": ["keep", "text", "owner", "due", "quote", "grounded"],
           "open_points": ["keep", "text", "quote", "grounded"]}

st.set_page_config(page_title="Meeting notes agent", layout="wide")
st.title("Meeting notes agent")
st.caption("Notes with a source quote for every item. Nothing is saved until you approve it.")

with st.sidebar:
    ami_dir = Path(st.text_input("AMI folder", "data/ami"))
    backend = st.radio("Model", ["Ollama", "Mock (no model)"], horizontal=True)
    model = st.text_input("Ollama model", "qwen2.5:7b", disabled=backend != "Ollama")
    memory = Memory.load(st.text_input("Memory file", "data/memory.json"))
    st.markdown(f"**Learned so far:** {len(memory.corrections)} corrected meetings, {len(memory.rules)} rules")
    for r in memory.rules:
        st.markdown(f"- {r}")
    new_rule = st.text_input("Add a rule", placeholder="e.g. Write owners as roles, not letters")
    if st.button("Save rule") and new_rule:
        memory.add_rule(new_rule)
        st.rerun()

if not (ami_dir / "abstractive").exists():
    st.warning(f"No AMI data in {ami_dir}. Run scripts/download_ami.sh first, or use tests/fixtures/ami.")
    st.stop()

meeting_id = st.selectbox("Meeting", list_meetings(ami_dir))
meeting = load_meeting(ami_dir, meeting_id)
transcript = meeting.transcript()

if st.button("Generate notes", type="primary"):
    client = MockClient() if backend.startswith("Mock") else OllamaClient(model=model)
    with st.spinner("Planning the outline, then writing the notes..."):
        notes = generate_notes(client, transcript, memory)
    st.session_state["notes"] = {"meeting": meeting_id, "data": notes.to_dict(), "calls": client.calls}

state = st.session_state.get("notes")
if state and state["meeting"] == meeting_id:
    data = state["data"]
    seconds = sum(c["seconds"] for c in state["calls"])
    items = [i for c in CATEGORIES for i in data[c]]
    grounded = sum(1 for i in items if i["grounded"])
    a, b, c = st.columns(3)
    a.metric("Items", len(items))
    b.metric("With a quote found in the transcript", f"{grounded}/{len(items)}")
    c.metric("Generation time", f"{seconds:.0f} s")
    if data["outline"]:
        st.markdown("**Outline:** " + " → ".join(data["outline"]))

    edited = {}
    for cat in CATEGORIES:
        st.subheader(LABELS[cat])
        df = pd.DataFrame(data[cat] or [], columns=[c for c in COLUMNS[cat] if c != "keep"])
        df.insert(0, "keep", df["grounded"].fillna(False).astype(bool) if len(df) else [])
        edited[cat] = st.data_editor(
            df, key=f"ed_{cat}", num_rows="dynamic", width="stretch",
            column_config={"grounded": st.column_config.CheckboxColumn("quote found", disabled=True),
                           "keep": st.column_config.CheckboxColumn("keep")})

    if st.button("Approve and save corrections"):
        corrected = {cat: [{k: v for k, v in row.items() if k not in ("keep", "grounded")}
                           for row in edited[cat].to_dict("records")
                           if row.get("keep", True) and str(row.get("text") or "").strip()]
                     for cat in CATEGORIES}
        memory.add_correction(meeting_id, data, corrected)
        st.success("Saved. The next meeting's notes will follow your corrections.")

with st.expander("Transcript"):
    st.text(transcript)
with st.expander("AMI human summary (reference)"):
    for cat in CATEGORIES:
        st.markdown(f"**{LABELS[cat]}**")
        for s in meeting.reference.get(cat, []):
            st.markdown(f"- {s}")
