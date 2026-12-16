"""Check the aggregate release with Python's standard library."""
import csv
from pathlib import Path
from statistics import mean, stdev

def rows(name):
    with (Path(__file__).parent / "data" / (name + ".csv")).open(newline="") as f:
        return list(csv.DictReader(f))

def verify():
    pairs = rows("transitions")
    both, fixed, lost, missed = [sum(int(r[key]) for r in pairs)
                                for key in ("both_correct", "corrected", "lost", "both_wrong")]
    n = both + fixed + lost + missed
    assert (n, both, fixed, lost, missed) == (248, 120, 32, 5, 91)
    print(f"Matched tools   {both+lost}/{n} to {both+fixed}/{n}, "
          f"{(fixed-lost)/n*100:.2f} pp, error reduction {(fixed-lost)/(fixed+missed):.1%}")
    area, = rows("area")
    n = int(area["images"])
    a, b = [float(area[key])/n for key in ("static_total_abs_px","full_total_abs_px")]
    assert (n, round(a), round(b)) == (179, 16528, 13156)
    print(f"Polyp area MAE  {a:.1f} to {b:.1f} pixels, reduction {1-b/a:.1%}")
    effects = rows("holdout_effects")
    assert len(effects) == 56
    for row in effects:
        assert abs(float(row["delta"]) - (float(row["value"])-float(row["baseline"]))) < 1e-9
    ct = rows("ct")
    held = [r for r in ct if r["split"] == "holdout"]
    assert len(ct) == 4 and len(held) == 2
    for r in ct:
        effect = float(r["messages"]) - float(r["independent"])
        if r in held:
            e, = [v for v in effects if v["dataset"] == r["dataset"] and v["method"] == "messages"
                  and v["metric"] == "positive_dice" and v["control"] == "independent"]
            assert abs(float(e["delta"]) - effect) < 1e-9
        print(f'{r["dataset"]} {r["split"]}   {r["wins"]}/{r["scans"]} improved, Dice {effect:+.4f}')
    assert sum(int(r["wins"]) for r in held) == 21 and sum(int(r["scans"]) for r in held) == 23
    overall, *categories = rows("answers")
    for field in ("questions", "static", "direct", "full"):
        assert int(overall[field]) == sum(int(r[field]) for r in categories)
    print("Initial comparison (%)", {k:round(100*int(overall[k])/int(overall["questions"]),2)
                                    for k in ("direct","static","full")})
    matrix = {(r["method"], r["dataset"]):[float(r[s]) for s in ("26","43","82")] for r in rows("dice_seeds")}
    assert len(matrix) == 30
    print("Figure 2a   paired differences vs Static-S1 in percentage points (mean, sample SD)")
    for (method,dataset), values in matrix.items():
        if method != "Static-S1":
            diffs = [100*(x-y) for x,y in zip(values,matrix["Static-S1",dataset])]
            print(method, dataset, f"{mean(diffs):+.4f}", f"{stdev(diffs):.4f}")

if __name__ == "__main__":
    verify()
