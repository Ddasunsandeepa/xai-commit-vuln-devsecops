
"""Frozen conventional baseline implementation."""

import numpy as np

from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression


MODES = ("message", "code", "combined")

MAX_FEATURES = 15000
MAX_PATCH_BYTES = 32768
SEED = 42


def build_texts(messages, patches, mode):

    assert mode in MODES
    assert len(messages) == len(patches)

    if mode == "message":
        return list(messages)

    if mode == "code":
        return list(patches)

    return [
        f"MESSAGE {message}\nCODE {patch}"
        for message, patch in zip(messages, patches)
    ]


def build_model():

    return Pipeline([
        (
            "tfidf",
            TfidfVectorizer(
                ngram_range=(1, 2),
                max_features=MAX_FEATURES,
                lowercase=True,
                token_pattern=r"(?u)\b\w\w+\b",
                sublinear_tf=True
            )
        ),
        (
            "classifier",
            LogisticRegression(
                max_iter=2000,
                class_weight="balanced",
                solver="liblinear",
                random_state=SEED
            )
        )
    ])


def fit_baseline(messages, patches, labels, mode):

    labels = np.asarray(labels, dtype=int)

    assert set(np.unique(labels)) == {0, 1}

    model = build_model()

    model.fit(
        build_texts(messages, patches, mode),
        labels
    )

    assert list(model.classes_) == [0, 1]

    return model


def predict_baseline(model, messages, patches, mode):

    probabilities = model.predict_proba(
        build_texts(messages, patches, mode)
    )[:, 1]

    assert np.isfinite(probabilities).all()
    assert ((probabilities >= 0) &
            (probabilities <= 1)).all()

    return probabilities
