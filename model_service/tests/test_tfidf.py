"""Tests for the TF-IDF feature builder."""

import pandas as pd

from pricing.text.tfidf import TfidfFeatures


def _df(descriptions):
    return pd.DataFrame({"job_description": descriptions})


def test_fit_transform_caps_at_max_features():
    # Repeated terms so min_df=2 keeps a vocabulary (real corpus is 1432 rows).
    df = _df([
        "replace kitchen sink faucet",
        "replace bathroom sink faucet",
        "install water heater gas",
        "install water heater electric",
        "paint bedroom walls interior",
        "paint bathroom walls interior",
    ])
    builder = TfidfFeatures(max_features=10)
    out = builder.fit_transform(df)
    assert out.shape[0] == 6
    assert 0 < out.shape[1] <= 10
    assert all(c.startswith("tfidf_") for c in out.columns)


def test_transform_unseen_text_is_safe():
    train = _df(["replace faucet", "install heater", "paint walls", "replace heater faucet"])
    builder = TfidfFeatures(max_features=5)
    builder.fit(train)
    out = builder.transform(_df(["completely novel description xyz"]))
    assert out.shape == (1, len(builder.feature_names_))
    # No NaNs.
    assert not out.isna().any().any()


def test_feature_names_stable_across_transforms():
    df = _df(["replace faucet now", "install heater today", "paint walls fast", "replace faucet today"])
    builder = TfidfFeatures(max_features=5)
    builder.fit(df)
    names_first = list(builder.feature_names_)
    builder.transform(df)
    assert list(builder.feature_names_) == names_first


def test_missing_description_treated_as_empty():
    builder = TfidfFeatures(max_features=5)
    builder.fit(_df(["replace faucet", "install heater", "replace heater"]))
    out = builder.transform(pd.DataFrame({"job_description": [None]}))
    assert out.shape == (1, len(builder.feature_names_))
    assert (out.iloc[0] == 0).all()
