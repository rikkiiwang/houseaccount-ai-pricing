"""Tests for the injectable LLM client wrapper."""

from pricing.llm.client import FakeLLMClient


def test_fake_client_returns_queued_json():
    fake = FakeLLMClient(responses=[{"complexity": 3}, {"complexity": 5}])
    out1 = fake.extract_json(system="s", user="u", tool_name="t", schema={"type": "object"})
    out2 = fake.extract_json(system="s", user="u", tool_name="t", schema={"type": "object"})
    assert out1 == {"complexity": 3}
    assert out2 == {"complexity": 5}


def test_fake_client_records_calls():
    fake = FakeLLMClient(responses=[{"ok": True}])
    fake.extract_json(system="sys", user="usr", tool_name="extract", schema={"type": "object"})
    assert fake.calls[0]["system"] == "sys"
    assert fake.calls[0]["user"] == "usr"
    assert fake.calls[0]["tool_name"] == "extract"


def test_fake_client_cycles_last_response_when_exhausted():
    fake = FakeLLMClient(responses=[{"v": 1}])
    assert fake.extract_json(system="", user="", tool_name="t", schema={}) == {"v": 1}
    assert fake.extract_json(system="", user="", tool_name="t", schema={}) == {"v": 1}
