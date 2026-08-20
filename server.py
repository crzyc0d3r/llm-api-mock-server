"""A local mock server that speaks the OpenAI and Anthropic chat APIs.

Point your app or CI suite at http://localhost:8080 instead of the real
provider and every request is answered locally, deterministically, and
for free. Responses are constructed from the pydantic contracts in
``schemas.py``, so they always match the schema the drift checker
validates — never a stale hand-saved JSON fixture.

Inspired by the approach used in https://github.com/CopilotKit/aimock

Usage:
    uvicorn server:app --port 8080

    # OpenAI-style client
    client = openai.OpenAI(base_url="http://localhost:8080/v1", api_key="mock")

    # Anthropic-style client
    client = anthropic.Anthropic(base_url="http://localhost:8080", api_key="mock")
"""

from __future__ import annotations

import asyncio
import json
import time
import uuid

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse

from schemas import (
    AnthropicUsage,
    ChatChoice,
    ChatCompletionChunk,
    ChatCompletionChunkChoice,
    ChatCompletionChunkDelta,
    ChatCompletionResponse,
    ChatMessage,
    MessagesResponse,
    TextBlock,
    Usage,
)

app = FastAPI(title="llm-api-mock-server")


def _mock_reply(messages: list[dict]) -> str:
    """Deterministic reply derived from the last user message.

    Deterministic output is the point: assertions in CI stay stable
    across runs, machines, and provider pricing changes.
    """
    last_user = next(
        (m.get("content") or "" for m in reversed(messages) if m.get("role") == "user"),
        "",
    )
    if isinstance(last_user, list):  # content-block style messages
        last_user = " ".join(
            b.get("text", "") for b in last_user if isinstance(b, dict)
        )
    return f"[mock] echo({len(last_user)} chars): {last_user[:120]}"


def _token_estimate(text: str) -> int:
    return max(1, len(text) // 4)


# --------------------------------------------------------------------------
# OpenAI-compatible endpoint
# --------------------------------------------------------------------------

@app.post("/v1/chat/completions")
async def chat_completions(request: Request):
    body = await request.json()
    messages = body.get("messages", [])
    model = body.get("model", "mock-model")
    reply = _mock_reply(messages)
    prompt_tokens = sum(_token_estimate(str(m.get("content", ""))) for m in messages)

    if body.get("stream"):
        return StreamingResponse(
            _stream_openai(reply, model), media_type="text/event-stream"
        )

    resp = ChatCompletionResponse(
        model=model,
        choices=[
            ChatChoice(
                index=0,
                message=ChatMessage(role="assistant", content=reply),
                finish_reason="stop",
            )
        ],
        usage=Usage(
            prompt_tokens=prompt_tokens,
            completion_tokens=_token_estimate(reply),
            total_tokens=prompt_tokens + _token_estimate(reply),
        ),
    )
    return JSONResponse(resp.model_dump())


async def _stream_openai(reply: str, model: str):
    """Server-sent events matching the provider's streaming chunk format."""
    chunk_id = f"chatcmpl-{uuid.uuid4().hex[:24]}"
    created = int(time.time())
    words = reply.split(" ")
    for i, word in enumerate(words):
        chunk = ChatCompletionChunk(
            id=chunk_id,
            created=created,
            model=model,
            choices=[
                ChatCompletionChunkChoice(
                    index=0,
                    delta=ChatCompletionChunkDelta(
                        role="assistant" if i == 0 else None,
                        content=word if i == 0 else f" {word}",
                    ),
                    finish_reason=None,
                )
            ],
        )
        yield f"data: {json.dumps(chunk.model_dump())}\n\n"
        await asyncio.sleep(0)  # yield control; no artificial latency
    final = ChatCompletionChunk(
        id=chunk_id,
        created=created,
        model=model,
        choices=[
            ChatCompletionChunkChoice(
                index=0, delta=ChatCompletionChunkDelta(), finish_reason="stop"
            )
        ],
    )
    yield f"data: {json.dumps(final.model_dump())}\n\n"
    yield "data: [DONE]\n\n"


# --------------------------------------------------------------------------
# Anthropic-compatible endpoint
# --------------------------------------------------------------------------

@app.post("/v1/messages")
async def messages(request: Request):
    body = await request.json()
    msgs = body.get("messages", [])
    model = body.get("model", "mock-model")
    reply = _mock_reply(msgs)
    input_tokens = sum(_token_estimate(str(m.get("content", ""))) for m in msgs)

    resp = MessagesResponse(
        model=model,
        content=[TextBlock(text=reply)],
        stop_reason="end_turn",
        usage=AnthropicUsage(
            input_tokens=input_tokens, output_tokens=_token_estimate(reply)
        ),
    )
    return JSONResponse(resp.model_dump())


@app.get("/health")
async def health():
    return {"status": "ok", "endpoints": ["/v1/chat/completions", "/v1/messages"]}
