"""Ranking evaluation: recall@k and NDCG@k, computed per user, then averaged.

Why these two metrics:

  * recall@k answers "of the movies this user actually liked and we held out,
    how many are in the top k we showed them". It ignores ordering.
  * NDCG@k is the same idea with position weighting: a hit at rank 1 counts
    more than a hit at rank 10, normalised by the best possible ordering.

Both are computed for one user at a time and then averaged over users, so a
user with 30 held-out likes does not drown out a user with 2. A pooled average
would do exactly that.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def mask_seen(scores: np.ndarray, train: pd.DataFrame) -> np.ndarray:
    """Copy of `scores` with training items set to -inf so they can't be recommended."""
    masked = scores.astype(np.float64, copy=True)
    masked[train["user"].to_numpy(), train["item"].to_numpy()] = -np.inf
    return masked


def _dcg(hit_positions, k: int) -> float:
    return sum(1.0 / np.log2(p + 2) for p in hit_positions if p < k)


def evaluate_scores(
    scores: np.ndarray,
    train: pd.DataFrame,
    test: pd.DataFrame,
    k_list=(10, 20),
    threshold: float = 4.0,
) -> tuple[pd.DataFrame, dict]:
    """Return per-user metric rows and an aggregate summary."""
    n_users, n_items = scores.shape
    masked = mask_seen(scores, train)

    max_k = max(k_list)
    top = np.argsort(-masked, axis=1)[:, :max_k]

    # items the user actually liked in the held-out window
    liked = test[test["rating"] >= threshold]
    relevant = {int(u): set(g["item"].astype(int)) for u, g in liked.groupby("user")}
    train_sizes = train.groupby("user")["item"].size().to_dict()

    rows = []
    for u in range(n_users):
        rel = relevant.get(u, set())
        if not rel:
            # no liked items held out -> recall and NDCG are undefined for this
            # user; including them as 0.0 would punish every model equally but
            # make the numbers meaningless, so they are skipped and reported.
            continue
        ranked = top[u]
        row = {"user": u, "n_relevant": len(rel), "n_train": int(train_sizes.get(u, 0))}
        for k in k_list:
            hits = [pos for pos, item in enumerate(ranked[:k]) if item in rel]
            row[f"recall@{k}"] = len(hits) / len(rel)
            idcg = _dcg(range(min(len(rel), k)), k)
            row[f"ndcg@{k}"] = _dcg(hits, k) / idcg if idcg > 0 else 0.0
        rows.append(row)

    per_user = pd.DataFrame(rows)
    summary: dict = {"users_evaluated": int(len(per_user))}
    for k in k_list:
        for metric in ("recall", "ndcg"):
            col = f"{metric}@{k}"
            values = per_user[col].to_numpy()
            summary[col] = float(values.mean())
            summary[f"{col}_se"] = float(values.std(ddof=1) / np.sqrt(len(values)))
    # how much of the catalogue any model ever shows: 1.0 = every item appears
    summary[f"coverage@{k_list[0]}"] = float(
        len(np.unique(top[:, : k_list[0]])) / n_items
    )
    return per_user, summary


def activity_breakdown(per_user: pd.DataFrame, k: int = 10) -> dict:
    """Mean recall@k split by how many training ratings the user had.

    This is the cheap way to see the cold-start story in numbers instead of
    asserting it in prose.
    """
    buckets = pd.cut(
        per_user["n_train"],
        bins=[0, 20, 50, 100, np.inf],
        labels=["<=20", "21-50", "51-100", "100+"],
    )
    grouped = per_user.groupby(buckets, observed=True)[f"recall@{k}"]
    return {
        str(label): {"users": int(count), "recall": float(mean)}
        for label, (count, mean) in zip(grouped.size().index, zip(grouped.size(), grouped.mean()))
    }


def paired_bootstrap(
    per_user_a: pd.DataFrame,
    per_user_b: pd.DataFrame,
    column: str,
    n_boot: int = 2000,
    seed: int = 0,
) -> float:
    """P(model A's mean is not better than model B's), by resampling users.

    Both models are scored on exactly the same users, so the comparison is
    paired: resample users with replacement and look at the mean difference.
    The returned number is the share of resamples where the difference is <= 0.
    It is a rough significance check, not a substitute for a proper test.
    """
    diff = per_user_a[column].to_numpy() - per_user_b[column].to_numpy()
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, diff.size, size=(n_boot, diff.size))
    return float((diff[idx].mean(axis=1) <= 0).mean())
