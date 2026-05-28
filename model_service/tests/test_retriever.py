"""Tests for the kNN comparable retriever."""

import pytest

pytest.importorskip("sentence_transformers")

import pandas as pd

from pricing.rag.retriever import Retriever


@pytest.fixture(scope="module")
def priced_df():
    return pd.DataFrame({
        "job_description": [
            "replace kitchen sink shutoff valve",
            "install 50 gallon gas water heater",
            "unclog main sewer line backup",
            "paint two bedroom interior walls",
            "mow lawn and trim hedges",
        ],
        "service_category_norm": ["plumbing", "plumbing", "plumbing", "painting", "landscaping-lawn"],
        "final_price": [150.0, 1800.0, 400.0, 600.0, 90.0],
        "zip_code": ["78704", "78704", "75062", "33484", "33324"],
    })


def test_retrieve_returns_k_same_category_comparables(priced_df):
    r = Retriever(k=2).fit(priced_df)
    comps = r.retrieve("fix leaking sink valve", "plumbing")
    assert len(comps) == 2
    assert all(c["service_category_norm"] == "plumbing" for c in comps)
    assert all("final_price" in c for c in comps)


def test_retrieve_falls_back_across_categories_when_sparse(priced_df):
    r = Retriever(k=3).fit(priced_df)
    comps = r.retrieve("aerate the lawn", "landscaping-lawn")  # only 1 in-category
    assert len(comps) == 3  # backfills from other categories
