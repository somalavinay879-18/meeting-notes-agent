"""The MCP server, tested through a real MCP client session in memory (no network, no model)."""
import asyncio
import json
from pathlib import Path

import pytest

pytest.importorskip("mcp")
from mcp.shared.memory import create_connected_server_and_client_session  # noqa: E402

from meetnotes.ami import load_meeting  # noqa: E402
from meetnotes.llm import MockClient  # noqa: E402
from meetnotes.mcp_server import build_server  # noqa: E402

AMI = Path(__file__).parent / "fixtures" / "ami"


def _call(server, name, args=None):
    async def go():
        async with create_connected_server_and_client_session(server._mcp_server) as client:
            if name is None:
                return await client.list_tools()
            return await client.call_tool(name, args or {})
    return asyncio.run(go())


def _json(result):
    assert not result.isError, result.content
    return json.loads(result.content[0].text)


def _server(tmp_path):
    return build_server(client_factory=MockClient, memory_path=str(tmp_path / "memory.json"), ami_dir=str(AMI))


def test_lists_all_tools(tmp_path):
    names = {t.name for t in _call(_server(tmp_path), None).tools}
    assert names == {"generate_meeting_notes", "approve_notes", "add_rule", "get_learned_style",
                     "list_ami_meetings", "get_ami_transcript"}


def test_generate_notes_over_mcp(tmp_path):
    transcript = load_meeting(AMI, "TS9001a").transcript()
    notes = _json(_call(_server(tmp_path), "generate_meeting_notes", {"transcript": transcript}))
    assert notes["decisions"] and notes["action_items"]
    assert all(i["grounded"] and i["quote"] for c in ("decisions", "action_items", "open_points") for i in notes[c])
    assert notes["summary"]["items"] >= 3


def test_approve_and_rule_are_learned(tmp_path):
    server = _server(tmp_path)
    _call(server, "add_rule", {"rule": "Write owners as roles"})
    _call(server, "approve_notes", {"meeting_ref": "TS9001a", "generated": {},
                                    "approved": {"decisions": ["Rechargeable battery"]}})
    style = _json(_call(server, "get_learned_style"))
    assert style == {"rules": ["Write owners as roles"], "approved_meetings": 1, "recent": ["TS9001a"]}


def test_empty_transcript_is_an_error(tmp_path):
    assert _call(_server(tmp_path), "generate_meeting_notes", {"transcript": "  "}).isError


def test_ami_demo_tools(tmp_path):
    server = _server(tmp_path)
    listed = " ".join(c.text for c in _call(server, "list_ami_meetings").content)
    assert "TS9001a" in listed and "TS9001b" in listed
    text = _call(server, "get_ami_transcript", {"meeting_id": "TS9001a"}).content[0].text
    assert text.startswith("[00:00] A: Okay, let's start.")
