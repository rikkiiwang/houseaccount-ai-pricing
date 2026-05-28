"""Injectable LLM client wrapper.

`LLMClient` calls Anthropic with a single forced tool to get structured JSON back.
`FakeLLMClient` returns queued canned responses so every consumer is testable
without an API key or network.
"""

from __future__ import annotations

from typing import Any


class BaseLLMClient:
    def extract_json(self, system: str, user: str, tool_name: str, schema: dict) -> dict:
        raise NotImplementedError


class FakeLLMClient(BaseLLMClient):
    """Deterministic test double. Returns queued responses; repeats the last when exhausted."""

    def __init__(self, responses: list[dict]) -> None:
        self._responses = list(responses)
        self._i = 0
        self.calls: list[dict[str, Any]] = []

    def extract_json(self, system: str, user: str, tool_name: str, schema: dict) -> dict:
        self.calls.append({"system": system, "user": user, "tool_name": tool_name, "schema": schema})
        if self._i < len(self._responses):
            resp = self._responses[self._i]
            self._i += 1
            return resp
        return self._responses[-1] if self._responses else {}


class LLMClient(BaseLLMClient):
    """Real Anthropic-backed client using forced tool use for structured output."""

    def __init__(self, api_key: str, model: str, max_tokens: int = 1024) -> None:
        import anthropic

        self._client = anthropic.Anthropic(api_key=api_key)
        self._model = model
        self._max_tokens = max_tokens

    def extract_json(self, system: str, user: str, tool_name: str, schema: dict) -> dict:
        tool = {"name": tool_name, "description": "Return structured output.", "input_schema": schema}
        msg = self._client.messages.create(
            model=self._model,
            max_tokens=self._max_tokens,
            system=system,
            tools=[tool],
            tool_choice={"type": "tool", "name": tool_name},
            messages=[{"role": "user", "content": user}],
        )
        for block in msg.content:
            if getattr(block, "type", None) == "tool_use":
                return dict(block.input)
        return {}
