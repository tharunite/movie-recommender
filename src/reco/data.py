"""Loading MovieLens 100K and building the train/test split.

The dataset is 100,000 explicit ratings (1-5 stars) from 943 users on 1,682
movies, collected between September 1997 and April 1998. Every user rated at
least 20 movies, which is why leave-last-out evaluation is possible at all.

The split is the one thing every number in the README depends on, so it is
kept in one place:

  * per user, sort that user's ratings by timestamp (ties broken by item id)
  * the most recent 20% (at least 1) go to test, the rest to train

This mimics "given everything you did before now, what should we show you
next". It is not the same as predicting a random held-out rating, and it is
stricter: the test items are the newest ones, and tastes drift.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = REPO_ROOT / "data" / "ml-100k"


@dataclass
class Dataset:
    ratings: pd.DataFrame   # columns: user, item, rating, timestamp (0-based ids)
    n_users: int
    n_items: int
    titles: pd.Series       # item id -> "Toy Story (1995)"

    @property
    def n_ratings(self) -> int:
        return len(self.ratings)

    @property
    def density(self) -> float:
        return self.n_ratings / (self.n_users * self.n_items)


def load_movielens(data_dir: Path | str = DATA_DIR) -> Dataset:
    """Read u.data and u.item, remap ids to 0..n-1 so they can index arrays."""
    data_dir = Path(data_dir)
    ratings_path = data_dir / "u.data"
    if not ratings_path.exists():
        raise FileNotFoundError(
            f"{ratings_path} not found. Run `python scripts/download_data.py` first."
        )

    raw = pd.read_csv(
        ratings_path,
        sep="\t",
        names=["user", "item", "rating", "timestamp"],
        dtype={"user": np.int32, "item": np.int32, "rating": np.int8, "timestamp": np.int64},
    )

    user_ids = np.sort(raw["user"].unique())
    item_ids = np.sort(raw["item"].unique())
    user_index = {u: i for i, u in enumerate(user_ids)}
    item_index = {m: i for i, m in enumerate(item_ids)}

    ratings = pd.DataFrame(
        {
            "user": raw["user"].map(user_index).astype(np.int32),
            "item": raw["item"].map(item_index).astype(np.int32),
            "rating": raw["rating"].astype(np.float32),
            "timestamp": raw["timestamp"].astype(np.int64),
        }
    )

    items = pd.read_csv(
        data_dir / "u.item",
        sep="|",
        encoding="latin-1",
        usecols=[0, 1],
        names=["item", "title"],
        dtype={"item": np.int32, "title": str},
    )
    items["item"] = items["item"].map(item_index)
    titles = items.set_index("item")["title"]

    return Dataset(ratings=ratings, n_users=len(user_ids), n_items=len(item_ids), titles=titles)


def make_split(
    dataset: Dataset,
    test_frac: float = 0.2,
    min_ratings: int = 5,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Leave-last-N-out split: newest `test_frac` of each user's ratings is test."""
    ratings = dataset.ratings.sort_values(["user", "timestamp", "item"], kind="mergesort")

    per_user = ratings.groupby("user")["item"].transform("size")
    ratings = ratings[per_user >= min_ratings]

    # cumcount from the end: 0 is each user's newest rating
    rank_from_end = ratings.groupby("user").cumcount(ascending=False)
    n_per_user = ratings.groupby("user")["item"].transform("size")
    n_test = np.maximum(1, np.rint(n_per_user.to_numpy() * test_frac).astype(int))

    is_test = rank_from_end.to_numpy() < n_test
    train = ratings[~is_test].reset_index(drop=True)
    test = ratings[is_test].reset_index(drop=True)
    return train, test
