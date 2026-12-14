#!/usr/bin/env python3
"""Pick ALS hyperparameters on a validation split carved out of the training data.

The test split is never touched here. Each user's newest 10% of *training*
ratings becomes validation; the model is fitted on the rest. The winning
configuration is then hardcoded as the default in reco.models.ALSImplicit and
the final numbers are produced by `python -m reco.cli eval`.

    python scripts/tune_als.py            # ~30s on a laptop
"""
from __future__ import annotations

import itertools
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from reco.data import Dataset, REPO_ROOT, load_movielens, make_split  # noqa: E402
from reco.evaluate import evaluate_scores  # noqa: E402
from reco.models import ALSImplicit  # noqa: E402

GRID = {
    "factors": [16, 32, 48],
    "reg": [0.05, 0.1, 0.2, 0.5],
    "alpha": [1.0, 5.0, 10.0],
}


def main() -> None:
    dataset = load_movielens()
    train, _test = make_split(dataset)

    inner = Dataset(ratings=train, n_users=dataset.n_users, n_items=dataset.n_items, titles=dataset.titles)
    fit_train, val = make_split(inner, test_frac=0.1)
    print(f"tuning split: {len(fit_train):,} fit / {len(val):,} validation ratings")

    rows = []
    for factors, reg, alpha in itertools.product(GRID["factors"], GRID["reg"], GRID["alpha"]):
        started = time.perf_counter()
        model = ALSImplicit(factors=factors, reg=reg, alpha=alpha, iters=15).fit(
            fit_train, dataset.n_users, dataset.n_items
        )
        _per_user, summary = evaluate_scores(model.scores(), fit_train, val, k_list=(10,))
        rows.append(
            {
                "factors": factors,
                "reg": reg,
                "alpha": alpha,
                "recall@10": round(summary["recall@10"], 4),
                "ndcg@10": round(summary["ndcg@10"], 4),
                "seconds": round(time.perf_counter() - started, 1),
            }
        )
        print(f"  factors={factors:<3} reg={reg:<5} alpha={alpha:<5} "
              f"recall@10={rows[-1]['recall@10']:.4f} ndcg@10={rows[-1]['ndcg@10']:.4f}")

    rows.sort(key=lambda r: r["ndcg@10"], reverse=True)
    print("\nbest by validation NDCG@10:")
    for row in rows[:5]:
        print(f"  {row}")

    out = REPO_ROOT / "results" / "als_tuning.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(
        json.dumps(
            {
                "protocol": "validation = newest 10% of each user's training ratings; test split untouched",
                "selected_by": "ndcg@10",
                "best": rows[0],
                "all": rows,
            },
            indent=2,
        )
        + "\n"
    )
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
