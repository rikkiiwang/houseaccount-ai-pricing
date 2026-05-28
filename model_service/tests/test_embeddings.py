"""Tests for the embedding feature builder."""

import pandas as pd
import pytest

pytest.importorskip("sentence_transformers")


@pytest.fixture(scope="module")
def corpus():
    return pd.DataFrame({
        "job_description": [
            "replace kitchen sink shutoff valve",
            "install 50 gallon gas water heater",
            "paint interior bedroom walls two coats",
            "exterior window washing two story home",
            "repair central air conditioner not cooling",
            "mow lawn and trim hedges weekly",
            "treat home for bed bugs heat treatment",
            "mount 65 inch tv on drywall",
            "unclog main sewer line backup",
            "deep clean three bedroom apartment move out",
        ]
    })


def test_fit_transform_reduces_to_n_components(corpus):
    from pricing.text.embeddings import EmbeddingFeatures

    builder = EmbeddingFeatures(n_components=4)
    out = builder.fit_transform(corpus)
    assert out.shape == (10, 4)
    assert builder.feature_names_ == ["emb_0", "emb_1", "emb_2", "emb_3"]


def test_n_components_clamped_to_corpus_size(corpus):
    from pricing.text.embeddings import EmbeddingFeatures

    # Requesting more components than samples should clamp without error.
    builder = EmbeddingFeatures(n_components=50)
    out = builder.fit_transform(corpus)
    assert out.shape[0] == 10
    assert out.shape[1] <= 10


def test_transform_single_row(corpus):
    from pricing.text.embeddings import EmbeddingFeatures

    builder = EmbeddingFeatures(n_components=4)
    builder.fit(corpus)
    out = builder.transform(pd.DataFrame({"job_description": ["fix a leaky faucet"]}))
    assert out.shape == (1, 4)
    assert not out.isna().any().any()


def test_missing_description_treated_as_empty(corpus):
    from pricing.text.embeddings import EmbeddingFeatures

    builder = EmbeddingFeatures(n_components=4)
    builder.fit(corpus)
    out = builder.transform(pd.DataFrame({"job_description": [None]}))
    assert out.shape == (1, 4)
    assert not out.isna().any().any()
