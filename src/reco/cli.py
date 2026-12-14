"""Command line entry point.

    python -m reco.cli eval                       # the table in the README
    python -m reco.cli recommend --user 42        # top 10 for one user
    python -m reco.cli similar --movie "toy story"  # nearest neighbours

Run from the repo root with PYTHONPATH=src (or `pip install -e .`), or use the
Makefile targets.
"""
from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from .data import REPO_ROOT, load_movielens, make_split
from .evaluate import activity_breakdown, evaluate_scores, mask_seen, paired_bootstrap
from .models import build_model

MODEL_ORDER = ["random", "popularity", "item-knn", "als"]
RESULTS_DIR = REPO_ROOT / "results"


def _prepare():
    dataset = load_movielens()
    train, test = make_split(dataset)
    return dataset, train, test


def _fmt_table(rows: list[dict], columns: list[str]) -> str:
    widths = {c: max(len(c), max(len(str(r[c])) for r in rows)) for c in columns}
    header = "  ".join(c.ljust(widths[c]) for c in columns)
    lines = [header, "  ".join("-" * widths[c] for c in columns)]
    for row in rows:
        lines.append("  ".join(str(row[c]).ljust(widths[c]) for c in columns))
    return "\n".join(lines)


def cmd_eval(args: argparse.Namespace) -> None:
    dataset, train, test = _prepare()
    print(
        f"MovieLens 100K: {dataset.n_ratings:,} ratings, {dataset.n_users} users, "
        f"{dataset.n_items} items, density {dataset.density:.4f}"
    )
    print(f"split: {len(train):,} train / {len(test):,} test ratings (newest 20% per user)")
    print()

    k_list = tuple(args.k)
    scores_by_model: dict[str, np.ndarray] = {}
    summaries: dict[str, dict] = {}
    per_users: dict[str, pd.DataFrame] = {}
    timings: dict[str, float] = {}
    params: dict[str, dict] = {}

    for name in args.models:
        started = time.perf_counter()
        model = build_model(name).fit(train, dataset.n_users, dataset.n_items)
        scores = model.scores()
        elapsed = time.perf_counter() - started
        per_user, summary = evaluate_scores(scores, train, test, k_list=k_list)
        scores_by_model[name] = scores
        summaries[name] = summary
        per_users[name] = per_user
        timings[name] = elapsed
        params[name] = model.describe()
        print(f"  fitted {name:<11} in {elapsed:5.1f}s")

    print()
    columns = ["model"] + [f"{m}@{k}" for k in k_list for m in ("recall", "ndcg")] + [f"coverage@{k_list[0]}"]
    rows = []
    for name in args.models:
        s = summaries[name]
        row = {"model": name}
        for k in k_list:
            row[f"recall@{k}"] = f"{s[f'recall@{k}']:.4f}"
            row[f"ndcg@{k}"] = f"{s[f'ndcg@{k}']:.4f}"
        row[f"coverage@{k_list[0]}"] = f"{s[f'coverage@{k_list[0]}']:.3f}"
        rows.append(row)
    table = _fmt_table(rows, columns)
    print(table)
    print()
    for k in k_list:
        for metric in ("recall", "ndcg"):
            col = f"{metric}@{k}"
            parts = [f"{n} {summaries[n][col]:.4f}+-{summaries[n][col + '_se']:.4f}" for n in args.models]
            print(f"  {col:<9} mean +- SE   " + " | ".join(parts))
    print(f"  users evaluated: {summaries[args.models[0]]['users_evaluated']}")
    print()

    # paired comparisons that the README quotes: each model vs the baseline,
    # and the two collaborative filtering models against each other
    comparisons = [
        (a, b) for a, b in (("item-knn", "popularity"), ("als", "popularity"), ("als", "item-knn"))
        if a in per_users and b in per_users
    ]
    if comparisons:
        fmt = lambda v: "<0.0005" if v == 0 else f"{v:.4f}"  # noqa: E731
        print("paired bootstrap over users, 2000 resamples, P(first model is not better)")
        for a, b in comparisons:
            p_recall = paired_bootstrap(per_users[a], per_users[b], "recall@10")
            p_ndcg = paired_bootstrap(per_users[a], per_users[b], "ndcg@10")
            print(f"  {a + ' vs ' + b:<26} recall@10 {fmt(p_recall):>7} | ndcg@10 {fmt(p_ndcg):>7}")
        print()

    breakdown = {name: activity_breakdown(per_users[name], k_list[0]) for name in args.models}
    print(f"recall@{k_list[0]} by number of training ratings per user")
    bucket_rows = []
    buckets = list(breakdown[args.models[0]].keys())
    for bucket in buckets:
        row = {"n_train": bucket}
        row["users"] = breakdown[args.models[0]][bucket]["users"]
        for name in args.models:
            row[name] = f"{breakdown[name][bucket]['recall']:.3f}"
        bucket_rows.append(row)
    print(_fmt_table(bucket_rows, ["n_train", "users"] + list(args.models)))

    RESULTS_DIR.mkdir(exist_ok=True)
    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "dataset": {
            "name": "MovieLens 100K",
            "n_ratings": int(dataset.n_ratings),
            "n_users": int(dataset.n_users),
            "n_items": int(dataset.n_items),
            "density": round(float(dataset.density), 5),
        },
        "split": {
            "protocol": "leave-last-out: newest 20% of each user's ratings by timestamp",
            "n_train": int(len(train)),
            "n_test": int(len(test)),
            "relevance_threshold": 4.0,
            "k": list(k_list),
        },
        "models": {
            name: {
                **summaries[name],
                "fit_seconds": round(timings[name], 2),
                "params": params[name],
            }
            for name in args.models
        },
        "recall_by_activity": breakdown,
        "paired_bootstrap_p_values": {
            f"{a}_vs_{b}": {
                "recall@10": paired_bootstrap(per_users[a], per_users[b], "recall@10"),
                "ndcg@10": paired_bootstrap(per_users[a], per_users[b], "ndcg@10"),
            }
            for a, b in comparisons
        },
    }
    (RESULTS_DIR / "metrics.json").write_text(json.dumps(payload, indent=2) + "\n")
    print(f"\nwrote {RESULTS_DIR / 'metrics.json'}")


def cmd_recommend(args: argparse.Namespace) -> None:
    dataset, train, test = _prepare()
    if not 1 <= args.user <= dataset.n_users:
        raise SystemExit(f"--user must be between 1 and {dataset.n_users}")

    user = args.user - 1  # u.data ids start at 1, internal ids at 0
    model = build_model(args.model).fit(train, dataset.n_users, dataset.n_items)
    scores = mask_seen(model.scores(), train)

    seen = train[train["user"] == user].sort_values("rating", ascending=False)
    held_out = test[test["user"] == user]

    print(f"user {args.user}: {len(seen)} training ratings, {len(held_out)} held out")
    print("liked before (rating 5, newest first):")
    for _, row in seen[seen["rating"] >= 5].tail(5).iloc[::-1].iterrows():
        print(f"  {row['rating']:.0f}  {dataset.titles.get(int(row['item']), '?')}")
    print()

    ranking = np.argsort(-scores[user])[: args.k]
    counts = np.bincount(train["item"].to_numpy(), minlength=dataset.n_items)
    liked_held_out = set(held_out.loc[held_out["rating"] >= 4, "item"].astype(int).tolist())

    print(f"top {args.k} from {args.model}:")
    print(f"  {'#':>2}  {'title':<44} {'score':>8}  {'ratings':>7}  note")
    hits = 0
    for rank, item in enumerate(ranking, start=1):
        title = dataset.titles.get(int(item), f"item {item}")
        note = ""
        if int(item) in liked_held_out:
            note = "held-out like (hit)"
            hits += 1
        print(f"  {rank:>2}  {title[:44]:<44} {scores[user, item]:>8.3f}  {counts[item]:>7}  {note}")

    if liked_held_out:
        print(
            f"\nthis user has {len(liked_held_out)} held-out likes; "
            f"{hits} in the top {args.k}"
        )


def cmd_similar(args: argparse.Namespace) -> None:
    dataset, train, _ = _prepare()
    needle = args.movie.lower()
    matches = [i for i, t in dataset.titles.items() if needle in str(t).lower()]
    if not matches:
        raise SystemExit(f"no movie title contains {args.movie!r}")
    if len(matches) > 1:
        print("matching titles:")
        for i in matches[:10]:
            print(f"  {dataset.titles[i]}")
        raise SystemExit("narrow the query")

    item = int(matches[0])
    model = build_model("item-knn").fit(train, dataset.n_users, dataset.n_items)
    sims = model.similarity[item]
    neighbours = np.argsort(-sims)[: args.k]
    counts = np.bincount(train["item"].to_numpy(), minlength=dataset.n_items)

    print(f"nearest neighbours of {dataset.titles[item]} (item-item cosine):")
    print(f"  {'#':>2}  {'title':<44} {'cosine':>6}  {'ratings':>7}")
    for rank, other in enumerate(neighbours, start=1):
        print(
            f"  {rank:>2}  {dataset.titles.get(int(other), '?')[:44]:<44} "
            f"{sims[other]:>6.3f}  {counts[other]:>7}"
        )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="reco", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p_eval = sub.add_parser("eval", help="train every model and print the comparison table")
    p_eval.add_argument("--k", type=int, nargs="+", default=[10, 20])
    p_eval.add_argument("--models", nargs="+", default=MODEL_ORDER)
    p_eval.set_defaults(func=cmd_eval)

    p_rec = sub.add_parser("recommend", help="recommend for one user")
    p_rec.add_argument("--user", type=int, required=True, help="MovieLens user id, 1-943")
    p_rec.add_argument("--k", type=int, default=10)
    p_rec.add_argument("--model", default="als", choices=MODEL_ORDER)
    p_rec.set_defaults(func=cmd_recommend)

    p_sim = sub.add_parser("similar", help="items most similar to a given movie")
    p_sim.add_argument("--movie", required=True, help="part of the title, e.g. 'toy story'")
    p_sim.add_argument("--k", type=int, default=10)
    p_sim.set_defaults(func=cmd_similar)

    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
