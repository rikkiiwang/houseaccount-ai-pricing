"""Sentence-embedding feature builder: MiniLM embeddings reduced via PCA.

Embeddings come from the local sentence-transformers model all-MiniLM-L6-v2
(384-dim, downloaded once from Hugging Face). PCA, fit on the training corpus,
reduces them to n_components dims so the GBM feature count stays reasonable.
The SentenceTransformer model is loaded lazily and shared at the module level to
avoid reloading the ~80 MB model per builder instance.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
_model_cache = {}


def _get_model():
    if _MODEL_NAME not in _model_cache:
        from sentence_transformers import SentenceTransformer

        _model_cache[_MODEL_NAME] = SentenceTransformer(_MODEL_NAME)
    return _model_cache[_MODEL_NAME]


class EmbeddingFeatures:
    def __init__(self, n_components: int = 32) -> None:
        self.n_components = n_components
        self.pca_: PCA | None = None
        self.feature_names_: list[str] = []

    @staticmethod
    def _texts(df: pd.DataFrame) -> list[str]:
        return df["job_description"].fillna("").astype(str).tolist()

    def _embed(self, df: pd.DataFrame) -> np.ndarray:
        model = _get_model()
        return np.asarray(model.encode(self._texts(df), show_progress_bar=False))

    def fit(self, df: pd.DataFrame) -> "EmbeddingFeatures":
        raw = self._embed(df)
        n = min(self.n_components, raw.shape[0], raw.shape[1])
        self.pca_ = PCA(n_components=n, random_state=42)
        self.pca_.fit(raw)
        self.feature_names_ = [f"emb_{i}" for i in range(n)]
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        assert self.pca_ is not None, "EmbeddingFeatures must be fit before transform"
        raw = self._embed(df)
        reduced = self.pca_.transform(raw)
        return pd.DataFrame(reduced, index=df.index, columns=self.feature_names_)

    def fit_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        return self.fit(df).transform(df)
