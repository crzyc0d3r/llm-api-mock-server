# llm-api-mock-server

A local mock server that speaks the OpenAI (`/v1/chat/completions`, including SSE streaming) and Anthropic (`/v1/messages`) chat APIs, plus a schema-drift checker that keeps the mock honest.

## Why

Every CI run of an LLM-powered app that hits the real provider APIs gets billed at real rates, and for teams pushing hundreds of commits a day that adds up. The usual fix — pointing tests at a fake local server that returns a hand-saved response — has a hidden failure mode: the saved response freezes the provider's schema on the day it was recorded. Providers keep adding fields and changing types, so the tests keep passing against a schema that is no longer valid while the real integration breaks in production.

This project demonstrates the fix popularized by [CopilotKit/aimock](https://github.com/CopilotKit/aimock):

1. The mock never serves frozen JSON. It **builds every response from typed schema contracts** (`schemas.py`), so mock responses are schema-valid by construction.
2. A **drift checker** periodically sends the same probe request to the real provider (in one scheduled CI job, with that repo's own keys) and validates the live response against the same contracts. When a provider changes its schema, the check fails, the contracts get updated, and a patch ships — every consumer picks up the corrected schema by upgrading, while their own CI stays fully offline and free.

## Code map

| File | Responsibility |
|---|---|
| `schemas.py` | Pydantic contracts for OpenAI chat-completion (+ streaming chunk) and Anthropic messages responses — the single source of truth for "what a valid response looks like". |
| `server.py` | FastAPI mock server. Deterministic replies, correct response envelopes built from `schemas.py`, SSE streaming for the OpenAI endpoint, `/health` probe. |
| `drift_check.py` | Validates the mock's responses against the contracts (always), and the real providers' responses (only when `OPENAI_API_KEY` / `ANTHROPIC_API_KEY` are set). Exit code 1 on drift. |
| `tests/test_mock.py` | The offline suite a consuming app's CI would run: schema validity, determinism, streaming shape — zero network, zero cost. |

## Architecture

```mermaid
flowchart LR
    subgraph Your CI - offline, free
        T[test suite] -->|HTTP| M[mock server<br/>server.py]
        M -->|responses built from| S[schema contracts<br/>schemas.py]
    end
    subgraph One scheduled job - real keys
        D[drift_check.py] -->|probe| M
        D -->|same probe| P[real provider APIs]
        D -->|validate both against| S
        D -->|drift detected| U[update schemas,<br/>ship patch release]
    end
```

## Run

```bash
pip install -r requirements.txt

# offline test suite (what consumers run in CI)
pytest tests/ -v

# start the mock and point your app at it
uvicorn server:app --port 8080
# OpenAI client: base_url="http://localhost:8080/v1", api_key="mock"
# Anthropic client: base_url="http://localhost:8080", api_key="mock"

# schema-drift check (offline part)
uvicorn server:app --port 8080 &
python drift_check.py

# full drift check against live providers (optional; needs real keys)
OPENAI_API_KEY=sk-... ANTHROPIC_API_KEY=sk-ant-... python drift_check.py
```

No API keys are required for anything except the optional live drift check; keys are read only from environment variables.
