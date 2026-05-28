"""Tests for the RAG pricer (mocked LLM + fake retriever, no key)."""

from pricing.llm.client import FakeLLMClient
from pricing.rag.pricer import RagPricer


class _FakeRetriever:
    def retrieve(self, query, category_norm):
        return [
            {"job_description": "similar job a", "final_price": 140.0, "service_category_norm": category_norm},
            {"job_description": "similar job b", "final_price": 160.0, "service_category_norm": category_norm},
        ]


def test_price_returns_numeric_estimate_from_llm():
    fake = FakeLLMClient(responses=[{"midpoint": 150.0, "lo": 120.0, "hi": 185.0, "confidence": 0.7}])
    pricer = RagPricer(llm=fake, retriever=_FakeRetriever())
    out = pricer.price("fix leaky sink", "plumbing")
    assert out["midpoint"] == 150.0
    assert out["lo"] == 120.0
    assert out["hi"] == 185.0


def test_prompt_includes_comparable_prices():
    fake = FakeLLMClient(responses=[{"midpoint": 150.0, "lo": 120.0, "hi": 185.0, "confidence": 0.7}])
    pricer = RagPricer(llm=fake, retriever=_FakeRetriever())
    pricer.price("fix leaky sink", "plumbing")
    user_prompt = fake.calls[0]["user"]
    assert "140" in user_prompt and "160" in user_prompt


def test_missing_fields_default_safely():
    fake = FakeLLMClient(responses=[{"midpoint": 150.0}])
    pricer = RagPricer(llm=fake, retriever=_FakeRetriever())
    out = pricer.price("x", "plumbing")
    assert out["lo"] <= out["midpoint"] <= out["hi"]
    assert 0.0 <= out["confidence"] <= 1.0
