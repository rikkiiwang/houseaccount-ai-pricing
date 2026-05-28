"""LLM scope extractor with a JSON file cache keyed by sha256(category, description)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from pricing.llm.client import BaseLLMClient
from pricing.scope.schemas import default_scope, schema_for_category, scope_to_features

_SYSTEM = (
    "You extract structured scope signals from a home-service job description. "
    "Fill only fields you can infer; leave others at sensible defaults. Be terse and literal."
)


class ScopeExtractor:
    def __init__(self, llm: BaseLLMClient, cache_path: Path | str) -> None:
        self.llm = llm
        self.cache_path = Path(cache_path)
        self._cache: dict[str, dict] = {}
        if self.cache_path.exists():
            self._cache = json.loads(self.cache_path.read_text())

    @staticmethod
    def _key(category_norm: str, description: str) -> str:
        return hashlib.sha256(f"{category_norm}\x00{description}".encode()).hexdigest()

    def extract(self, category_norm: str, description: str) -> dict:
        key = self._key(category_norm, description)
        if key in self._cache:
            return self._cache[key]
        schema = schema_for_category(category_norm)
        user = f"Category: {category_norm}\nDescription: {description}"
        scope = self.llm.extract_json(system=_SYSTEM, user=user, tool_name="extract_scope", schema=schema)
        self._cache[key] = scope
        self._flush()
        return scope

    def extract_features(self, category_norm: str, description: str) -> dict[str, float]:
        if not isinstance(description, str) or not description.strip():
            return default_scope(category_norm)
        scope = self.extract(category_norm, description)
        return scope_to_features(scope)

    def _flush(self) -> None:
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        self.cache_path.write_text(json.dumps(self._cache, indent=0))
