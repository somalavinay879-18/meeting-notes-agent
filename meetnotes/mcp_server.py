"""MCP server: lets any MCP client (Claude Desktop, Cursor, other agents) use the notes agent.

Run:  python -m meetnotes.mcp_server            (stdio transport)

Tools
  generate_meeting_notes  transcript -> decisions, action items, open points, each with a source quote
  approve_notes           store the notes a person approved, so the next notes follow their style
  add_rule                store a standing rule ("write owners as roles")
  get_learned_style       what the agent has learned so far
  list_ami_meetings       demo data: meetings available in the AMI corpus folder
  get_ami_transcript      demo data: one AMI transcript

Nothing is applied anywhere: the server proposes notes, a person approves them.

Settings (environment variables)
  MEETNOTES_MODEL   Ollama model, default qwen2.5:7b
  OLLAMA_HOST       default http://localhost:11434
  MEETNOTES_MEMORY  corrections file, default data/memory.json
  MEETNOTES_AMI     AMI folder, default data/ami
  MEETNOTES_MOCK=1  use the mock model (no Ollama needed)
"""
from __future__ import annotations

import os
from pathlib import Path

from mcp.server.fastmcp import FastMCP

from .agent import generate_notes
from .ami import list_meetings, load_meeting
from .grounding import drop_ungrounded
from .llm import MockClient, OllamaClient
from .memory import Memory
from .schema import CATEGORIES


def _default_client():
    if os.environ.get("MEETNOTES_MOCK") == "1":
        return MockClient()
    return OllamaClient(model=os.environ.get("MEETNOTES_MODEL", "qwen2.5:7b"),
                        host=os.environ.get("OLLAMA_HOST", "http://localhost:11434"))


def build_server(client_factory=_default_client, memory_path: str | None = None,
                 ami_dir: str | None = None) -> FastMCP:
    memory_path = memory_path or os.environ.get("MEETNOTES_MEMORY", "data/memory.json")
    ami_dir = ami_dir or os.environ.get("MEETNOTES_AMI", "data/ami")
    mcp = FastMCP("meeting-notes-agent")

    @mcp.tool()
    def generate_meeting_notes(transcript: str, use_learned_style: bool = True,
                               drop_unsupported: bool = True) -> dict:
        """Turn a meeting transcript into proposed notes: decisions, action items (owner, due)
        and open points. Every item carries an exact quote from the transcript and a
        'grounded' flag. Items without a supporting quote are dropped unless
        drop_unsupported is false. The notes are a proposal for a person to approve."""
        if not transcript.strip():
            raise ValueError("transcript is empty")
        memory = Memory.load(memory_path) if use_learned_style else None
        notes = generate_notes(client_factory(), transcript, memory)
        items = [i for _, i in notes.items()]
        unsupported = sum(not i.grounded for i in items)
        if drop_unsupported:
            notes = drop_ungrounded(notes)
        result = notes.to_dict()
        result["summary"] = {
            "items": sum(len(result[c]) for c in CATEGORIES),
            "unsupported_items_found": unsupported,
            "unsupported_items_dropped": unsupported if drop_unsupported else 0,
            "learned_examples_used": len(memory.corrections[-2:]) if memory else 0,
        }
        return result

    @mcp.tool()
    def approve_notes(meeting_ref: str, generated: dict, approved: dict) -> str:
        """Store the notes a person approved after editing (same shape as
        generate_meeting_notes). Later notes follow the approved style."""
        Memory.load(memory_path).add_correction(meeting_ref, generated, approved)
        return f"Saved approved notes for {meeting_ref}."

    @mcp.tool()
    def add_rule(rule: str) -> str:
        """Store a standing rule for future notes, e.g. 'Write owners as roles, not letters'."""
        if not rule.strip():
            raise ValueError("rule is empty")
        Memory.load(memory_path).add_rule(rule)
        return f"Rule saved: {rule.strip()}"

    @mcp.tool()
    def get_learned_style() -> dict:
        """Rules and the number of approved meetings the agent learns from."""
        m = Memory.load(memory_path)
        return {"rules": m.rules, "approved_meetings": len(m.corrections),
                "recent": [c["meeting_id"] for c in m.corrections[-5:]]}

    @mcp.tool()
    def list_ami_meetings(limit: int = 20) -> list[str]:
        """Demo data: IDs of AMI corpus meetings with a human summary."""
        if not (Path(ami_dir) / "abstractive").exists():
            raise ValueError(f"No AMI data in {ami_dir}; run scripts/download_ami.sh")
        return list_meetings(ami_dir)[:limit]

    @mcp.tool()
    def get_ami_transcript(meeting_id: str) -> str:
        """Demo data: the transcript of one AMI meeting, '[mm:ss] A: text' per turn."""
        return load_meeting(ami_dir, meeting_id).transcript()

    return mcp


def main():
    build_server().run()


if __name__ == "__main__":
    main()
