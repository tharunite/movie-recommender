#!/usr/bin/env python3
"""Cheap checks on the pieces that the README's numbers depend on.

    python tests/test_smoke.py      # or: pytest tests/

No test framework needed: plain asserts, run from the repo root.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from reco.data import load_movielens, make_split  # noqa: E402
from reco.evaluate import evaluate_scores, mask_seen  # noqa: E402
from reco.models import ALSImplicit, ItemKNN, PopularityModel  # noqa: E402


def test_split_has_no_leakage() -> None:
    dataset = load_movielens()
    train, test = make_split(dataset)

    train_pairs = set(zip(train["user"], train["item"]))
    test_pairs = set(zip(test["user"], test["item"]))
    assert not (train_pairs & test_pairs), "an item appears in both train and test for the same user"

    # the held-out ratings are the newest ones for every user
    for user, group in test.groupby("user"):
        newest_train = train.loc[train["user"] == user, "timestamp"].max()
        assert group["timestamp"].min() >= newest_train, f"user {user}: test is not the newest slice"

    assert len(train) + len(test) == dataset.n_ratings
    assert 0.15 < len(test) / dataset.n_ratings < 0.25


def test_popularity_ranks_by_count() -> None:
    dataset = load_movielens()
    train, _ = make_split(dataset)
    model = PopularityModel().fit(train, dataset.n_users, dataset.n_items)
    counts = train["item"].value_counts()
    assert int(np.argmax(model.scores()[0])) == int(counts.index[0])


def test_seen_items_are_masked() -> None:
    dataset = load_movielens()
    train, _ = make_split(dataset)
    model = ItemKNN().fit(train, dataset.n_users, dataset.n_items)
    masked = mask_seen(model.scores(), train)
    assert np.isneginf(masked[train["user"].to_numpy(), train["item"].to_numpy()]).all()
    assert np.isfinite(masked).sum() == dataset.n_users * dataset.n_items - len(train)


def test_metrics_on_a_toy_case() -> None:
    """A model that puts the relevant item first must score 1.0 on recall@1 and NDCG@1."""
    train = pd.DataFrame({"user": [0, 1], "item": [0, 1], "rating": [5.0, 5.0], "timestamp": [1, 1]})
    test = pd.DataFrame({"user": [0, 1], "item": [2, 3], "rating": [5.0, 5.0], "timestamp": [2, 2]})
    scores = np.array([[-1.0, -1.0, 1.0, 0.0], [-1.0, -1.0, 0.0, 1.0]])
    per_user, summary = evaluate_scores(scores, train, test, k_list=(1,))
    assert summary["recall@1"] == 1.0
    assert summary["ndcg@1"] == 1.0
    assert summary["users_evaluated"] == 2

    # flipping the ranking to the bottom of the list drops recall to 0
    flipped = np.array([[-1.0, -1.0, 0.0, 1.0], [-1.0, -1.0, 1.0, 0.0]])
    _, summary = evaluate_scores(flipped, train, test, k_list=(1,))
    assert summary["recall@1"] == 0.0


def test_als_trains_on_synthetic_data() -> None:
    """Two latent groups: ALS should score in-group items above out-group items."""
    rng = np.random.default_rng(0)
    rows = []
    for user in range(40):
        group = user % 2
        items = rng.choice(np.arange(group * 10, group * 10 + 10), size=6, replace=False)
        rows.extend({"user": user, "item": int(i), "rating": 5.0, "timestamp": int(user * 10 + n)}
                    for n, i in enumerate(items))
    train = pd.DataFrame(rows)
    model = ALSImplicit(factors=8, reg=0.1, alpha=1.0, iters=10).fit(train, 40, 20)
    scores = model.scores()
    assert scores.shape == (40, 20)
    assert np.isfinite(scores).all()
    in_group = np.mean([scores[u, (u % 2) * 10:(u % 2) * 10 + 10].max() for u in range(40)])
    out_group = np.mean([scores[u, ((u + 1) % 2) * 10:((u + 1) % 2) * 10 + 10].max() for u in range(40)])
    assert in_group > out_group, f"in-group {in_group:.3f} should beat out-group {out_group:.3f}"


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for test in tests:
        test()
        print(f"ok  {test.__name__}")
    print(f"\n{len(tests)} passed")
