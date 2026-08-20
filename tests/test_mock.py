"""Offline test suite — exactly what a consuming app's CI would run.

No network, no API keys, no per-request cost. The mock guarantees
schema-valid responses because it builds them from the same pydantic
contracts the drift checker enforces.
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fastapi.testclient import TestClient  # noqa: E402

from schemas import ChatCompletionResponse, MessagesResponse  # noqa: E402
from server import app  # noqa: E402

client = TestClient(app)


def test_health():
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


def test_openai_chat_completion_matches_schema():
    r = client.post(
        "/v1/chat/completions",
        json={"model": "gpt-4o-mini", "messages": [{"role": "user", "content": "hi"}]},
    )
    assert r.status_code == 200
    parsed = ChatCompletionResponse.model_validate(r.json())
    assert parsed.choices[0].message.role == "assistant"
    assert "hi" in parsed.choices[0].message.content
    assert parsed.usage.total_tokens > 0


def test_openai_response_is_deterministic():
    payload = {"model": "m", "messages": [{"role": "user", "content": "same input"}]}
    a = client.post("/v1/chat/completions", json=payload).json()
    b = client.post("/v1/chat/completions", json=payload).json()
    assert a["choices"] == b["choices"]  # ids/timestamps differ, content must not


def test_openai_streaming_chunks():
    with client.stream(
        "POST",
        "/v1/chat/completions",
        json={
            "model": "m",
            "stream": True,
            "messages": [{"role": "user", "content": "stream me"}],
        },
    ) as r:
        assert r.status_code == 200
        events = [
            line[len("data: "):]
            for line in r.iter_lines()
            if line.startswith("data: ")
        ]
    assert events[-1] == "[DONE]"
    chunks = [json.loads(e) for e in events[:-1]]
    text = "".join(
        c["choices"][0]["delta"].get("content") or "" for c in chunks
    )
    assert "stream me" in text
    assert chunks[-1]["choices"][0]["finish_reason"] == "stop"


def test_anthropic_messages_matches_schema():
    r = client.post(
        "/v1/messages",
        json={
            "model": "claude-sonnet-5",
            "max_tokens": 32,
            "messages": [{"role": "user", "content": "hello"}],
        },
    )
    assert r.status_code == 200
    parsed = MessagesResponse.model_validate(r.json())
    assert parsed.stop_reason == "end_turn"
    assert "hello" in parsed.content[0].text
