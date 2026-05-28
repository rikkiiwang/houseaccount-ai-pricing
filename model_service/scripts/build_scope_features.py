"""Batch-extract scope for every row in the dataset → committed JSON cache.

Requires ANTHROPIC_API_KEY. Idempotent: rows already in the cache are skipped, so
re-runs only pay for new descriptions. Writes data/external/scope_extractions.json.
"""

from __future__ import annotations

import sys
from pathlib import Path

# Make the package importable regardless of how the script is invoked.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pricing.config import anthropic_api_key, scope_cache_path, scope_model
from pricing.data import load_dataset
from pricing.llm.client import LLMClient
from pricing.scope.extractor import ScopeExtractor

DATA = Path(__file__).resolve().parents[2] / "data" / "raw" / "houseaccount_pricing_sample.csv"


def main() -> int:
    key = anthropic_api_key()
    if not key:
        print("ANTHROPIC_API_KEY not set — cannot run batch scope extraction.", file=sys.stderr)
        return 1
    df = load_dataset(DATA)
    llm = LLMClient(api_key=key, model=scope_model())
    extractor = ScopeExtractor(llm=llm, cache_path=scope_cache_path())

    n = 0
    for row in df.itertuples(index=False):
        desc = getattr(row, "job_description", "")
        cat = getattr(row, "service_category_norm", "")
        if isinstance(desc, str) and desc.strip():
            extractor.extract(cat, desc)
            n += 1
            if n % 50 == 0:
                print(f"extracted {n} rows...")
    print(f"Done. Cache at {extractor.cache_path} ({len(extractor._cache)} entries).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
