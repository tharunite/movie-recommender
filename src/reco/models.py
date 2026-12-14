"""The recommenders being compared.

Every model exposes the same two methods:

    model.fit(train, n_users, n_items)   # train: DataFrame(user, item, rating, timestamp)
    model.scores()                       # (n_users, n_items) score matrix

Only the ranking inside a user's row matters, so the absolute scale of the
scores is irrelevant. Already-seen items are masked out at evaluation time
(see evaluate.py), not inside the models.
"""
from __future__ import annotations

import numpy as np

POSITIVE_THRESHOLD = 4.0  # a rating of 4 or 5 counts as "liked"


class PopularityModel:
    """Rank items by how many training interactions they have.

    The baseline a real model has to beat. Identical ranking for every user,
    so it cannot personalise at all.
    """

    name = "popularity"

    def fit(self, train, n_users: int, n_items: int):
        counts = np.bincount(train["item"].to_numpy(), minlength=n_items)
        self.counts = counts.astype(np.float64)
        self._n_users = n_users
        self._n_items = n_items
        return self

    def scores(self) -> np.ndarray:
        return np.tile(self.counts, (self._n_users, 1))

    def describe(self) -> dict:
        return {"score": "number of training interactions"}


class RandomModel:
    """Uniform random scores. Not a recommender - it is the floor of the metric."""

    name = "random"

    def __init__(self, seed: int = 0):
        self.seed = seed

    def fit(self, train, n_users: int, n_items: int):
        rng = np.random.default_rng(self.seed)
        self._scores = rng.random((n_users, n_items))
        return self

    def scores(self) -> np.ndarray:
        return self._scores

    def describe(self) -> dict:
        return {"seed": self.seed}


class ItemKNN:
    """Item-item cosine similarity over a binary "liked" matrix.

    A user is a bag of items they rated 4 or 5. Two items are similar if the
    same users liked both, so the score for item i is the sum of similarities
    to the user's liked items. This is the classic neighbourhood model; there
    is no training beyond building the 1682 x 1682 similarity matrix.
    """

    name = "item-knn"

    def __init__(self, positive_threshold: float = POSITIVE_THRESHOLD):
        self.positive_threshold = positive_threshold

    def fit(self, train, n_users: int, n_items: int):
        liked = train[train["rating"] >= self.positive_threshold]
        B = np.zeros((n_users, n_items), dtype=np.float64)
        B[liked["user"].to_numpy(), liked["item"].to_numpy()] = 1.0
        self.user_item = B

        norms = np.sqrt((B * B).sum(axis=0))
        norms[norms == 0] = 1.0
        sim = (B.T @ B) / np.outer(norms, norms)
        np.fill_diagonal(sim, 0.0)  # an item is not its own neighbour
        self.similarity = sim
        return self

    def scores(self) -> np.ndarray:
        return self.user_item @ self.similarity

    def describe(self) -> dict:
        return {
            "similarity": "cosine on the binary liked matrix",
            "positive_threshold": self.positive_threshold,
        }


class ALSImplicit:
    """Implicit-feedback matrix factorisation (Hu, Koren & Volinsky, 2008).

    Each rating of 4 or 5 becomes a preference p=1 with confidence
    c = 1 + alpha. Factors are solved by alternating least squares:

        x_u = (Y^T C_u Y + lambda I)^-1 Y^T C_u p_u

    Because every observed preference has the same confidence here (the data is
    binarised), Y^T C_u Y collapses to Y^T Y + alpha * Y_u^T Y_u, where Y_u is
    the submatrix of rows the user touched. Each solve is then a small
    (factors x factors) linear system, which is why this trains in seconds.

    The defaults below were picked on a validation split carved out of the
    training data, never on the test split: see scripts/tune_als.py and
    results/als_tuning.json.

    Unlike item-kNN this learns a dense vector per user and per item, so a user
    can be recommended an item that none of their neighbours rated, as long as
    the latent factors line up.
    """

    name = "als"

    def __init__(
        self,
        factors: int = 16,
        reg: float = 0.2,
        alpha: float = 1.0,
        iters: int = 15,
        seed: int = 0,
        positive_threshold: float = POSITIVE_THRESHOLD,
    ):
        self.factors = factors
        self.reg = reg
        self.alpha = alpha
        self.iters = iters
        self.seed = seed
        self.positive_threshold = positive_threshold

    def fit(self, train, n_users: int, n_items: int):
        liked = train[train["rating"] >= self.positive_threshold]
        users = liked["user"].to_numpy()
        items = liked["item"].to_numpy()

        order = np.argsort(users, kind="mergesort")
        users, items = users[order], items[order]
        bounds = np.searchsorted(users, np.arange(n_users + 1))
        self._user_items = [items[bounds[u]: bounds[u + 1]] for u in range(n_users)]

        item_order = np.argsort(items, kind="mergesort")
        i_items, i_users = items[item_order], users[item_order]
        i_bounds = np.searchsorted(i_items, np.arange(n_items + 1))
        self._item_users = [i_users[i_bounds[i]: i_bounds[i + 1]] for i in range(n_items)]

        rng = np.random.default_rng(self.seed)
        X = rng.normal(0.0, 0.01, (n_users, self.factors))
        Y = rng.normal(0.0, 0.01, (n_items, self.factors))
        eye = np.eye(self.factors)
        a = self.alpha

        for _ in range(self.iters):
            YtY = Y.T @ Y
            for u in range(n_users):
                idx = self._user_items[u]
                if idx.size == 0:
                    X[u] = 0.0
                    continue
                Ys = Y[idx]
                A = YtY + a * (Ys.T @ Ys) + self.reg * eye
                b = (1.0 + a) * Ys.sum(axis=0)
                X[u] = np.linalg.solve(A, b)

            XtX = X.T @ X
            for i in range(n_items):
                idx = self._item_users[i]
                if idx.size == 0:
                    Y[i] = 0.0
                    continue
                Xs = X[idx]
                A = XtX + a * (Xs.T @ Xs) + self.reg * eye
                b = (1.0 + a) * Xs.sum(axis=0)
                Y[i] = np.linalg.solve(A, b)

        self.user_factors = X
        self.item_factors = Y
        return self

    def scores(self) -> np.ndarray:
        return self.user_factors @ self.item_factors.T

    def describe(self) -> dict:
        return {
            "factors": self.factors,
            "reg": self.reg,
            "alpha": self.alpha,
            "iters": self.iters,
            "seed": self.seed,
            "positive_threshold": self.positive_threshold,
        }


def build_model(name: str):
    models = {
        "popularity": PopularityModel,
        "item-knn": ItemKNN,
        "als": ALSImplicit,
        "random": RandomModel,
    }
    if name not in models:
        raise ValueError(f"unknown model {name!r}; choose from {sorted(models)}")
    return models[name]()
