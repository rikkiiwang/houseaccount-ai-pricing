"""RAG pricer: prompt the LLM with retrieved comparable jobs to estimate a price."""

from __future__ import annotations

from pricing.llm.client import BaseLLMClient

_SYSTEM = (
    "You are a home-services pricing expert. Given a job and comparable past jobs with "
    "their final prices, estimate a fair price range. Return midpoint, lo, hi (USD), and a "
    "confidence in [0,1]. Anchor on the comparables; do not invent prices far outside them."
)

_SCHEMA = {
    "type": "object",
    "properties": {
        "midpoint": {"type": "number"},
        "lo": {"type": "number"},
        "hi": {"type": "number"},
        "confidence": {"type": "number"},
    },
    "required": ["midpoint", "lo", "hi", "confidence"],
}


class RagPricer:
    def __init__(self, llm: BaseLLMClient, retriever) -> None:
        self.llm = llm
        self.retriever = retriever

    def price(self, description: str, category_norm: str) -> dict:
        comps = self.retriever.retrieve(description, category_norm)
        lines = "\n".join(
            f"- ${c['final_price']:.0f}: {c['job_description']}" for c in comps
        )
        user = (
            f"Job category: {category_norm}\n"
            f"Job description: {description}\n\n"
            f"Comparable past jobs and their final prices:\n{lines}\n\n"
            f"Estimate this job's price."
        )
        out = self.llm.extract_json(system=_SYSTEM, user=user, tool_name="estimate_price", schema=_SCHEMA)

        midpoint = float(out.get("midpoint", 0.0)) or 1.0
        lo = float(out.get("lo", midpoint * 0.8))
        hi = float(out.get("hi", midpoint * 1.2))
        conf = float(out.get("confidence", 0.5))
        lo, hi = min(lo, midpoint), max(hi, midpoint)
        conf = min(max(conf, 0.0), 1.0)
        return {"midpoint": midpoint, "lo": max(lo, 1.0), "hi": hi, "confidence": conf}
