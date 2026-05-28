"""Tests for the cached LLM scope extractor (mocked LLM, no API key)."""

import json

from pricing.llm.client import FakeLLMClient
from pricing.scope.extractor import ScopeExtractor


def test_extract_calls_llm_on_cache_miss_and_caches(tmp_path):
    cache = tmp_path / "scope.json"
    fake = FakeLLMClient(responses=[{"urgency_signal": "high", "scope_complexity_1_5": 4}])
    ex = ScopeExtractor(llm=fake, cache_path=cache)

    scope = ex.extract("plumbing", "burst pipe flooding kitchen now")
    assert scope["urgency_signal"] == "high"
    assert len(fake.calls) == 1
    assert cache.exists()
    cached = json.loads(cache.read_text())
    assert len(cached) == 1


def test_extract_hits_cache_on_repeat(tmp_path):
    cache = tmp_path / "scope.json"
    fake = FakeLLMClient(responses=[{"urgency_signal": "low"}])
    ex = ScopeExtractor(llm=fake, cache_path=cache)
    ex.extract("plumbing", "same description")
    ex.extract("plumbing", "same description")
    assert len(fake.calls) == 1


def test_cache_key_includes_category(tmp_path):
    cache = tmp_path / "scope.json"
    fake = FakeLLMClient(responses=[{"a": 1}, {"a": 2}])
    ex = ScopeExtractor(llm=fake, cache_path=cache)
    ex.extract("plumbing", "desc")
    ex.extract("electrical", "desc")
    assert len(fake.calls) == 2


def test_extract_features_returns_numeric_columns(tmp_path):
    from pricing.scope.schemas import scope_feature_columns

    fake = FakeLLMClient(responses=[{"urgency_signal": "high", "two_story": True, "scope_complexity_1_5": 5}])
    ex = ScopeExtractor(llm=fake, cache_path=tmp_path / "c.json")
    feats = ex.extract_features("plumbing", "two story leak")
    assert set(feats.keys()) == set(scope_feature_columns())
    assert feats["scope_urgency"] == 2.0
    assert feats["scope_two_story"] == 1.0
