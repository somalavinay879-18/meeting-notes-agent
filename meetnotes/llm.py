"""LLM clients. Ollama runs locally (no data leaves the machine); Mock is for tests."""
from __future__ import annotations

import json
import re
import time

import requests


class OllamaClient:
    def __init__(self, model: str = "qwen2.5:7b", host: str = "http://localhost:11434",
                 num_ctx: int = 16384, temperature: float = 0.0, timeout: int = 600):
        self.model, self.host = model, host.rstrip("/")
        self.options = {"num_ctx": num_ctx, "temperature": temperature}
        self.timeout = timeout
        self.calls: list[dict] = []  # latency and token counts per call, for the report

    def chat(self, system: str, user: str, retries: int = 2) -> str:
        t0 = time.time()
        payload = {
            "model": self.model, "stream": False, "format": "json", "options": self.options,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
        }
        for attempt in range(retries + 1):
            r = requests.post(f"{self.host}/api/chat", timeout=self.timeout, json=payload)
            if r.ok:
                break
            if r.status_code == 404:
                raise RuntimeError(f"Ollama has no model '{self.model}'. Run: ollama pull {self.model}")
            if attempt == retries:
                raise RuntimeError(f"Ollama error {r.status_code}: {r.text[:300]}")
            time.sleep(5)  # the server often recovers after unloading/reloading the model
        data = r.json()
        self.calls.append({
            "seconds": round(time.time() - t0, 2),
            "prompt_tokens": data.get("prompt_eval_count", 0),
            "output_tokens": data.get("eval_count", 0),
        })
        return data["message"]["content"]


class MockClient:
    """Deterministic stand-in: outline from the first turns, items from keyword lines.

    Good enough to test the pipeline end to end without a model.
    """

    def __init__(self):
        self.calls: list[dict] = []

    def chat(self, system: str, user: str) -> str:
        self.calls.append({"seconds": 0.0, "prompt_tokens": len(user) // 4, "output_tokens": 0})
        if '"supported"' in system:  # verifier: accept only quotes that mention "agreed"
            return json.dumps({"supported": "agreed" in user.lower()})
        lines = re.findall(r"^\[\d+:\d+\] ([A-Z]): (.+)$", user, flags=re.M)
        if '"outline"' in system and "decisions" not in system:
            return json.dumps({"outline": [text[:40] for _, text in lines[:3]]})
        out = {"decisions": [], "action_items": [], "open_points": []}
        for speaker, text in lines:
            low = text.lower()
            quote = " ".join(text.split()[:8])
            if "decide" in low or "agreed" in low or "let's go with" in low:
                out["decisions"].append({"text": text, "quote": quote})
            elif "i will" in low or "i'll" in low:
                out["action_items"].append({"text": text, "quote": quote, "owner": speaker, "due": ""})
            elif "problem" in low or "not sure" in low:
                out["open_points"].append({"text": text, "quote": quote})
        return json.dumps(out)
