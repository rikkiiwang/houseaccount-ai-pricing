"""kNN retriever over MiniLM embeddings: find comparable priced jobs.

Reuses Plan 2's embedding model (raw 384-dim, no PCA — we want full fidelity for
similarity). Prefers same-category comparables, backfilling across categories when
the category is sparse.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from pricing.text.embeddings import _get_model


class Retriever:
    def __init__(self, k: int = 8) -> None:
        self.k = k
        self.df_: pd.DataFrame | None = None
        self.emb_: np.ndarray | None = None

    def fit(self, priced_df: pd.DataFrame) -> "Retriever":
        self.df_ = priced_df.reset_index(drop=True).copy()
        model = _get_model()
        texts = self.df_["job_description"].fillna("").astype(str).tolist()
        self.emb_ = np.asarray(model.encode(texts, show_progress_bar=False))
        return self

    def _similarities(self, query: str) -> np.ndarray:
        model = _get_model()
        q = np.asarray(model.encode([query], show_progress_bar=False))[0]
        norms = np.linalg.norm(self.emb_, axis=1) * (np.linalg.norm(q) + 1e-9)
        return (self.emb_ @ q) / (norms + 1e-9)

    def retrieve(self, query: str, category_norm: str) -> list[dict]:
        assert self.df_ is not None and self.emb_ is not None, "Retriever must be fit"
        sims = self._similarities(query)
        order = np.argsort(-sims)

        same, other = [], []
        for idx in order:
            row = self.df_.iloc[idx]
            rec = {
                "job_description": row["job_description"],
                "service_category_norm": row["service_category_norm"],
                "final_price": float(row["final_price"]),
                "zip_code": row.get("zip_code"),
            }
            (same if row["service_category_norm"] == category_norm else other).append(rec)

        comps = same[: self.k]
        if len(comps) < self.k:
            comps += other[: self.k - len(comps)]
        return comps
