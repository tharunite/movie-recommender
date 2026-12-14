# Recommending movies from ratings

A recommender system on [MovieLens 100K](https://grouplens.org/datasets/movielens/100k/):
100,000 ratings from 943 users on 1,682 movies. It contains a popularity
baseline, two collaborative filtering models I wrote in NumPy, and an offline
evaluation that compares them on held-out data with recall@k and NDCG@k.

The comparison is the point. A recommender without a baseline proves nothing,
so every number below sits next to the baseline it has to beat.

## Results

Test set: the newest 20% of each user's ratings (20,000 ratings). A rating of 4
or 5 counts as relevant. Items the user already rated are removed from the
candidate set before ranking. Metrics are computed per user and averaged over
the 906 users who have at least one relevant item in their held-out slice (37
users rated everything they held out below 4, so recall is undefined for them).

| model | recall@10 | NDCG@10 | recall@20 | NDCG@20 | coverage@10 | fit time |
|---|---|---|---|---|---|---|
| random (floor, not a recommender) | 0.0081 | 0.0085 | 0.0125 | 0.0098 | 0.996 | 0.01s |
| popularity (baseline) | 0.0722 | 0.0909 | 0.1193 | 0.1029 | 0.043 | <0.1s |
| item-item cosine kNN | 0.1318 | 0.1606 | 0.2043 | 0.1768 | 0.133 | 0.1s |
| implicit ALS (matrix factorisation) | **0.1442** | **0.1702** | **0.2330** | **0.1914** | 0.231 | 0.9s |

Standard error over users for the two metrics at k=10: popularity +-0.0042 /
+-0.0049, item-kNN +-0.0061 / +-0.0068, ALS +-0.0064 / +-0.0065.
`coverage@10` is the share of the 1,682-item catalogue that appears in anyone's
top 10: popularity touches 4% of it, ALS 23%.

What that says:

- ALS finds about twice as many held-out likes in the top 10 as the popularity
  baseline (0.1442 vs 0.0722), and item-kNN about 1.8x. Both beat it on every
  metric here. Paired bootstrap over users (2,000 resamples): P(model <=
  popularity) is below 0.0005 on recall@10 and NDCG@10 for both.
- ALS beats item-kNN by 9% on recall@10 and 6% on NDCG@10. The paired
  difference is 0.0124 +- 0.0048, P(ALS <= kNN) = 0.005 on recall@10 and 0.029
  on NDCG@10. That is a real gap on this split, but a small one, and a
  different split could narrow it. I would not call matrix factorisation
  "better" from this alone.
- Popularity is a serious baseline, not a strawman. Ranking by how many people
  rated a movie gets 7.2% of held-out likes into the top 10 with no
  personalisation at all.

Reproduce with `make eval`. The table above is reproduced from
`results/metrics.json`.

## Dataset and split

MovieLens 100K: explicit 1-5 star ratings collected between September 1997 and
April 1998. Every user rated at least 20 movies. The matrix is 6.3% dense
(100,000 of 1.59M possible user-item pairs).

`scripts/download_data.py` fetches it into `data/`, which is gitignored.

The split is leave-last-out per user, not a random sample of ratings:

1. sort each user's ratings by timestamp
2. the newest 20% (at least 1 rating) goes to test, the rest to training

This asks the question a recommender actually faces: given everything this
person did before now, what should we show them next? A random split is
easier, because it lets the model see the future, and it overstates quality on
time-sensitive tastes.

## The models

All four share one interface (`fit`, then `scores() -> (n_users, n_items)`),
so the evaluation code does not care which one it is scoring.

### Popularity baseline

Score every item by how many times it appears in the training data. Same
ranking for every user, so it cannot personalise at all. This is the thing a
real model has to beat.

### Item-item cosine kNN

Binarise the training data at 4 stars: a user is a bag of movies they liked.
Two movies are similar if the same users liked both (cosine over the item
columns of that binary matrix). A user's score for a movie is the sum of its
similarities to the movies they liked. There is no training loop, just a
1,682 x 1,682 similarity matrix, which is why it fits in 0.1s.

### Implicit ALS (matrix factorisation)

Hu, Koren and Volinsky (2008). The fitting loop is about 40 lines of NumPy. Every
liked item becomes a preference `p=1` with confidence `c = 1 + alpha`, and the
model learns a 16-dimensional vector per user and per item by alternating least
squares:

```
x_u = (Y^T C_u Y + lambda I)^-1 Y^T C_u p_u
```

Because the data is binarised, every observed preference has the same
confidence, so `Y^T C_u Y` collapses to `Y^T Y + alpha * Y_u^T Y_u` where `Y_u`
holds only the item vectors the user touched. Each solve is then a 16x16 linear
system, and the whole model trains in under a second on a laptop CPU.

Hyperparameters (`factors=16, reg=0.2, alpha=1.0, iters=15`) were chosen on a
validation split carved out of the training data, never on the test split:
`scripts/tune_als.py` tries 36 combinations, `results/als_tuning.json` has the
full table. Alpha mattered far more than anything else: at 32 factors and
reg=0.1, moving alpha from 40 to 1 lifted validation NDCG@10 from 0.0941 to
0.1172. My first hand-picked config (alpha=40) actually scored *worse* than
item-kNN on the test set, which is what sent me looking.

## Running it

Python 3.9+, NumPy and pandas. Nothing else, and no install step: the package
is used straight from `src/` via `PYTHONPATH`.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

make data    # download MovieLens 100K into data/
make eval    # train all four models, print the table, write results/metrics.json
make tune    # re-run the ALS hyperparameter search on the validation split (~50s)
make test    # smoke tests
```

`make` sets `PYTHONPATH=src` for you. Without make:

```bash
PYTHONPATH=src python -m reco.cli eval
```

## Demo

```bash
PYTHONPATH=src python -m reco.cli recommend --user 42 --k 10
```

```
user 42: 146 training ratings, 37 held out
liked before (rating 5, newest first):
  5  When Harry Met Sally... (1989)
  5  Beauty and the Beast (1991)
  5  Apollo 13 (1995)
  5  Sneakers (1992)
  5  E.T. the Extra-Terrestrial (1982)

top 10 from als:
   #  title                                           score  ratings  note
   1  Braveheart (1995)                               0.976      273
   2  Independence Day (ID4) (1996)                   0.928      378  held-out like (hit)
   3  Rock, The (1996)                                0.885      330
   4  Babe (1995)                                     0.802      191
   5  Die Hard (1988)                                 0.736      217
   6  Amadeus (1984)                                  0.708      238
   7  Pulp Fiction (1994)                             0.685      356
   8  Mrs. Doubtfire (1993)                           0.683      144
   9  Four Weddings and a Funeral (1994)              0.673      207
  10  Gone with the Wind (1939)                       0.670      149

this user has 20 held-out likes; 1 in the top 10
```

The `ratings` column is how many training ratings that movie has. It is there
on purpose: most of this list is popular, and the note column marks the one
recommendation that turned out to be something the user actually liked in the
held-out window.

There is also a "why is this similar" view:

```bash
PYTHONPATH=src python -m reco.cli similar --movie "toy story"
```

```
nearest neighbours of Toy Story (1995) (item-item cosine):
   #  title                                        cosine  ratings
   1  Star Wars (1977)                              0.600      525
   2  Return of the Jedi (1983)                     0.541      463
   3  Empire Strikes Back, The (1980)               0.490      331
   4  Fargo (1996)                                  0.476      474
   5  Independence Day (ID4) (1996)                 0.473      378
   6  Raiders of the Lost Ark (1981)                0.468      375
   7  Silence of the Lambs, The (1991)              0.468      348
   8  Jerry Maguire (1996)                          0.467      345
```

## Cold start

Recall@10 by how many training ratings the user had:

| training ratings | users | mean relevant held-out items | popularity | item-kNN | ALS |
|---|---|---|---|---|---|
| <=20 (actually 16-20) | 118 | 2.9 | 0.085 | 0.182 | 0.171 |
| 21-50 | 313 | 5.2 | 0.075 | 0.159 | 0.178 |
| 51-100 | 190 | 10.2 | 0.080 | 0.116 | 0.123 |
| 100+ | 285 | 19.9 | 0.059 | 0.092 | 0.110 |

Read down a column only with care: users with few ratings also have few
relevant held-out items (2.9 on average), so each hit moves their recall a lot.
Compare across models within a bucket, not across buckets.

What it shows:

- **New user.** ALS has nothing to work with until a few likes exist: with
  16-20 ratings it is slightly behind item-kNN (0.171 vs 0.182), because kNN
  needs one liked movie to have neighbours, while a 16-factor vector needs more
  signal to settle. Neither is good. This is why the popularity baseline is not
  dead weight: for the least active users, "here is what everyone watches" still
  scores 0.085 recall@10, and for a user with literally no history it is the
  only thing that works at all.
- **New item.** Both CF models fail completely. A movie with no training
  interactions has an all-zero similarity row and an untrained factor vector,
  so it can never enter anyone's top 10. Nothing in this dataset fixes that.
  The usual answers are content features (genres, cast, text) or an
  exploration policy that shows new items to some users on purpose. Neither is
  in this repo.
- The table cannot go lower than 16 training ratings: every MovieLens user
  rated at least 20 movies, 20% of them are held out, and `min_ratings=5` in
  `data.make_split` drops anyone below that. So the real cold-start case of 1-4
  ratings is never measured here.

## Where it fails

- **One split, no cross-validation.** Every number comes from a single
  leave-last-out split. Standard errors are around 0.005, and the ALS-vs-kNN
  gap is about two of them. A different split could reorder the top two models.
- **Binarising throws away the rating.** A 3 ("fine") and a 1 ("hated it") are
  both treated as "not relevant". That is right for a top-k ranking task and
  wrong if the product needs predicted ratings or a "because you rated X 5
  stars" explanation.
- **The catalog is tiny and old.** 1,682 movies from 1998, 6.3% dense, with
  users who each rated at least 20 movies. Real catalogs are far larger and
  sparser, and both models get harder as density drops. Do not read these
  numbers as production performance.
- **Popularity bias survives.** ALS touches 23% of the catalog in the top 10,
  up from 4% for the popularity baseline, but the head of the catalog still
  dominates: every film in the demo list above has more than 140 ratings. Nothing here
  optimises for diversity, novelty, or how fresh a recommendation is.
- **Recall@10 is capped by the data, not just by the model.** A perfect
  ranker would score 0.8471 mean recall@10 here, not 1.0: 329 of the 906
  evaluated users have more than 10 relevant held-out items, and for a user
  with 20 likes a top 10 can only ever recall half of them.
- **No significance test beyond a bootstrap.** No correction for multiple
  comparisons across 36 tuning configs, no seed averaging for ALS (one seed,
  seed 0). The config that won on validation was not the best on test either: a
  32-factor, reg 0.1, alpha 1 variant scored 0.1502 recall@10 on test against
  the chosen config's 0.1442. I am reporting the validation pick, because
  switching to the test-best config now would be tuning on the test set. The
  gap between them is the size of the noise here.
- **kNN does not scale.** The similarity matrix is quadratic in the number of
  items: fine at 1,682, hopeless at millions without approximate nearest
  neighbours.
- **Offline metrics are not the product.** Recall and NDCG say nothing about
  whether someone clicks, watches, or comes back.

## What I learned

- A popularity baseline is a much higher bar than it looks. It gets 0.0722
  recall@10 with no model at all, and my first working ALS was nowhere near
  twice that. Random scoring gets 0.0081, so without the baseline I would have
  had no idea whether a model was doing anything.
- Most of my "improvement" was one hyperparameter. The same ALS code, with
  alpha moved from 40 to 1, went from losing to item-kNN to beating it. I had
  assumed the architecture was the interesting part; it was not.
- Ranking evaluation is mostly bookkeeping. Masking items the user already
  rated, deciding what counts as relevant, and computing the metrics per user
  then averaging changed the numbers more than swapping models did. Getting
  those three details wrong would have quietly inflated everything.
- The two models fail in opposite directions. kNN wins for the smallest users
  (0.182 vs 0.171), ALS wins for everyone else, and ALS is the one that puts
  23% of the catalog into recommendations instead of 4%. "Which model is
  better" depends on the user, not just the average.
- The size of a win depends on the metric and on k. ALS beats item-kNN by 9%
  on recall@10 but 14% on recall@20, and by 6% on NDCG@10 versus 8% on
  NDCG@20. Same two models, same data, different story depending on how many
  slots the product actually has. Quoting one number would have been a choice,
  not a fact.
- I trust the ALS-vs-popularity result (P < 0.0005) and I do not trust the
  ALS-vs-kNN result nearly as much (P = 0.005 on one split). Saying that out
  loud is part of the result.

## Layout

```
src/reco/data.py        loading MovieLens 100K, the leave-last-out split
src/reco/models.py      popularity, item-item kNN, implicit ALS, random floor
src/reco/evaluate.py    recall@k, NDCG@k, coverage, activity breakdown, bootstrap
src/reco/cli.py         eval / recommend / similar commands
scripts/download_data.py
scripts/tune_als.py     ALS hyperparameter search on a validation split
tests/test_smoke.py     split leakage, masking, metric correctness, ALS sanity
results/metrics.json    the numbers in this README
results/als_tuning.json the 36-config tuning table
```
