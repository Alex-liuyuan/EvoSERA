"""Rebuild the amended internal holdout comparisons from voxel counts (NumPy)."""
import csv
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DATASETS = ("totalsegmentator", "msd_liver", "autopet", "msd_hippocampus", "kvasir")
SEEDS = (26, 43, 82)


def rows(name):
    with (HERE / f"holdout_{name}.csv").open(newline="") as handle:
        return list(csv.DictReader(handle))


# Reconstruct each target, retaining empty references only for the all-target score.
scores = defaultdict(list)
hits = {}
absent = defaultdict(list)
references = {}
regions = rows("regions")
assert len(regions) == 12636
for row in regions:
    ds, case, method, target = (row[k] for k in ("dataset", "case", "method", "concept"))
    seed = int(row["seed"])
    tp, fp, fn, ref = (int(row[k]) for k in ("tp", "fp", "fn", "reference"))
    assert ref == tp + fn == references.setdefault((ds, case, target), ref)
    dice = 2 * tp / (tp + fp + ref) if ref else float(fp == 0)
    assert abs(dice - float(row["all_dice"])) < 1e-12
    scores[ds, method, "all_dice", case, seed].append(dice)
    if ref:
        scores[ds, method, "positive_dice", case, seed].append(dice)
        hits[ds, case, target, seed, method] = tp > 0
    else:
        absent[ds, method, target].append((fp, float(row["fp_ml"])))

for row in rows("negative"):
    values = np.array(absent[row["dataset"], row["method"], row["concept"]])
    assert len(values) == 3 * int(row["cases"])
    np.testing.assert_allclose(
        [*values.mean(axis=0), (values[:, 0] > 0).mean()],
        [float(row[k]) for k in ("mean_fp_voxels", "mean_fp_ml", "false_positive_rate")],
        atol=1e-12,
    )

cases = defaultdict(dict)
for row in rows("cases"):
    ds, m, metric, case = (row[k] for k in ("dataset", "method", "metric", "case"))
    v = np.array([np.mean(scores.pop((ds, m, metric, case, s))) for s in SEEDS])
    np.testing.assert_allclose(v, [float(row[f"seed_{s}"]) for s in SEEDS], atol=1e-12)
    assert abs(v.mean() - float(row["mean"])) < 1e-12
    cases[ds, m, metric][case] = v
assert not scores
assert [len(cases[d, "EvoSERA-Full", "all_dice"]) for d in DATASETS] == [10, 13, 4, 26, 100]

# Reuse the same paired bootstrap indices across methods within each stratum.
effects = rows("effects")
assert len(effects) == 56
for row in effects:
    group, m, ctl, metric = (row[k] for k in ("dataset", "method", "control", "metric"))
    estimates, draws, differences = [], [], []
    for ds in DATASETS if group == "equal_weight_5" else (group,):
        a, b = cases[ds, m, metric], cases[ds, ctl, metric]
        assert a.keys() == b.keys()
        x, y = (np.stack([data[i] for i in sorted(data)]) for data in (a, b))
        estimates.append((x.mean(), y.mean()))
        delta = x - y
        differences.append(delta)
        rng = np.random.default_rng(20261130 + DATASETS.index(ds))
        idx = rng.integers(len(x), size=(10000, len(x)))
        draws.append(delta.mean(axis=1)[idx].mean(axis=1))
    xbar, ybar = np.mean(estimates, axis=0)
    lo, hi = np.quantile(np.mean(draws, axis=0), [0.025, 0.975])
    np.testing.assert_allclose(
        [xbar, ybar, xbar - ybar, lo, hi],
        [float(row[k]) for k in ("value", "baseline", "delta", "lo", "hi")],
        rtol=0, atol=1e-12,
    )
    changes = np.concatenate(differences)
    assert len(changes) == int(row["n"])
    if ctl in ("B0", "Static-S1", "independent"):
        print(group, m, ctl, metric, "wins/n", int((changes.mean(axis=1) > 0).sum()),
              len(changes), "delta and CI", np.round([xbar - ybar, lo, hi], 5),
              "seed deltas", np.mean([v.mean(axis=0) for v in differences], axis=0).round(5))

for ds in DATASETS[:2]:
    paired = Counter((hit, hits[d, c, t, s, "messages"])
                     for (d, c, t, s, m), hit in hits.items() if d == ds and m == "independent")
    print(ds, "reference-positive targets, any overlap (independent, messages)", paired)
    for m in ("independent", "messages"):
        fps = [n > 0 for (d, method, t), vals in absent.items()
               if ds == d and method == m for n, volume in vals]
        print(ds, m, "false positives on absent targets", sum(fps), "of", len(fps))
stops = rows("rounds")
assert len({(r["case"], r["seed"]) for r in stops}) == len(stops) == 459
print("Full model rounds and recorded stop reason", Counter((r["rounds"], r["reason"]) for r in stops))
print("Verified all 56 paired contrasts from 12,636 region records.")
