"""TF-IDF feature builder over job_description.

Fits a TfidfVectorizer capped at max_features on the training corpus, then emits
a dense DataFrame with one column per vocabulary term. Unknown words at transform
time are ignored by the fitted vocabulary; missing descriptions become all-zero rows.
"""

from __future__ import annotations

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer


class TfidfFeatures:
    def __init__(self, max_features: int = 200) -> None:
        self.max_features = max_features
        self.vectorizer_ = TfidfVectorizer(
            max_features=max_features,
            stop_words="english",
            ngram_range=(1, 2),
            min_df=2,
        )
        self.feature_names_: list[str] = []

    @staticmethod
    def _texts(df: pd.DataFrame) -> list[str]:
        return df["job_description"].fillna("").astype(str).tolist()

    def fit(self, df: pd.DataFrame) -> "TfidfFeatures":
        self.vectorizer_.fit(self._texts(df))
        self.feature_names_ = [f"tfidf_{t}" for t in self.vectorizer_.get_feature_names_out()]
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        matrix = self.vectorizer_.transform(self._texts(df)).toarray()
        return pd.DataFrame(matrix, index=df.index, columns=self.feature_names_)

    def fit_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        return self.fit(df).transform(df)
