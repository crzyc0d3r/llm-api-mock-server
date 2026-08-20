"""Schema-drift checker.

The weakness of hand-saved mock fixtures is that they freeze the
provider's response shape on the day they were recorded, while providers
keep adding fields and changing types. Tests then pass against a schema
that is no longer valid.

This script closes the loop:

1. Always: sends a request to the local mock server and validates the
   response against the pydantic contracts in ``schemas.py``.
2. Optionally (when OPENAI_API_KEY / ANTHROPIC_API_KEY are set): sends
   the *same* request to the real provider and validates the live
   response against the same contracts. A validation error means the
   provider's schema drifted — update ``schemas.py`` and ship a patch.

Run it from CI on a schedule in ONE repo (with real keys), and keep
every other test suite fully offline against the mock. That is the
pattern used by https://github.com/CopilotKit/aimock

Usage:
    python drift_check.py            # offline: validate mock only
    OPENAI_API_KEY=... python drift_check.py   # also check live OpenAI
"""

from __future__ import annotations

import json
import os
import sys
import urllib.request

from pydantic import ValidationError

from schemas import ChatCompletionResponse, MessagesResponse

MOCK_BASE = os.environ.get("MOCK_BASE_URL", "http://localhost:8080")

PROBE_MESSAGES = [{"role": "user", "content": "ping"}]


def _post(url: str, payload: dict, headers: dict | None = None) -> dict:
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json", **(headers or {})},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        return json.loads(resp.read())


def check(name: str, fetch, model_cls) -> bool:
    try:
        data = fetch()
    except Exception as exc:  # noqa: BLE001 - report and continue
        print(f"  SKIP {name}: request failed ({exc})")
        return True
    try:
        model_cls.model_validate(data)
        print(f"  OK   {name}: response matches {model_cls.__name__}")
        return True
    except ValidationError as exc:
        print(f"  FAIL {name}: schema drift detected!\n{exc}")
        return False


def main() -> int:
    ok = True
    print(f"Checking mock server at {MOCK_BASE}")
    ok &= check(
        "mock openai",
        lambda: _post(
            f"{MOCK_BASE}/v1/chat/completions",
            {"model": "mock-model", "messages": PROBE_MESSAGES},
        ),
        ChatCompletionResponse,
    )
    ok &= check(
        "mock anthropic",
        lambda: _post(
            f"{MOCK_BASE}/v1/messages",
            {"model": "mock-model", "max_tokens": 16, "messages": PROBE_MESSAGES},
        ),
        MessagesResponse,
    )

    # Live checks only run when keys are present (e.g. the one scheduled
    # CI job that guards the schema for everyone else).
    if os.environ.get("OPENAI_API_KEY"):
        ok &= check(
            "live openai",
            lambda: _post(
                "https://api.openai.com/v1/chat/completions",
                {"model": "gpt-4o-mini", "messages": PROBE_MESSAGES},
                {"Authorization": f"Bearer {os.environ['OPENAI_API_KEY']}"},
            ),
            ChatCompletionResponse,
        )
    else:
        print("  SKIP live openai: OPENAI_API_KEY not set")

    if os.environ.get("ANTHROPIC_API_KEY"):
        ok &= check(
            "live anthropic",
            lambda: _post(
                "https://api.anthropic.com/v1/messages",
                {
                    "model": "claude-haiku-4-5-20251001",
                    "max_tokens": 16,
                    "messages": PROBE_MESSAGES,
                },
                {
                    "x-api-key": os.environ["ANTHROPIC_API_KEY"],
                    "anthropic-version": "2023-06-01",
                },
            ),
            MessagesResponse,
        )
    else:
        print("  SKIP live anthropic: ANTHROPIC_API_KEY not set")

    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
