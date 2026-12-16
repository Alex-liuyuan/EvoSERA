"""Reproduce Supplementary Table S22 from the two coded validation exports."""
import csv
from collections import Counter
from pathlib import Path
from statistics import mean, median

def read(name):
    with Path(__file__).with_name(name).open(newline="") as f:
        return list(csv.DictReader(f))

def difference(row, arm):
    return abs(float(row[arm + "_value"]) - float(row["reference"]))

def improvement(row, arm):
    return difference(row, "static") - difference(row, arm)

def completed(row):
    return row["static_numeric_completed"] == row["dynamic_numeric_completed"] == "1"

def values(rows, arm):
    # The two export processes assigned unrelated case numbers.
    # Normalize export precision only for the cross-file check.
    return Counter((r["dataset"], round(float(r["reference"]), 12), round(float(r["static_value"]), 12),
                    round(float(r[arm + "_value"]), 12)) for r in rows)

answers = [r for r in read("paired_vqa.csv") if r["measurable"] == "1"]
masks = read("e4_masks.csv")
for rows in [answers, masks]:
    assert len(rows) == len({r["case"] for r in rows}) == 248

pairs = [r for r in answers if completed(r)]
screened = [r for r in masks if r["static_pass"] == r["full_pass"] == "1"]
assert values(pairs, "dynamic") == values(screened, "full")
assert len(pairs) == 245
assert all(improvement(r, "full") != 0 for r in masks)
assert all(improvement(r, "dynamic") != 0 for r in pairs)

expected = {
    "kvasir": (74, 27, 4, 74, 138, 135, 176),
    "msd_liver": (0, 5, 1, 17, 11, 11, 23),
    "msd_hippocampus": (46, 0, 0, 0, 25, 25, 46),
    "all": (120, 32, 5, 91, 174, 171, 245),
}
def outcome(r):
    return r["static_correct"] + r["dynamic_correct"]

for dataset, counts in expected.items():
    def select(rows):
        return [r for r in rows if dataset == "all" or r["dataset"] == dataset]
    cells = Counter(outcome(r) for r in select(answers))
    pre = sum(improvement(r, "full") > 0 for r in select(masks))
    post = sum(improvement(r, "dynamic") > 0 for r in select(pairs))
    observed = tuple(cells[k] for k in ("11", "01", "10", "00")) + (pre, post, len(select(pairs)))
    print(dataset, observed)
    assert observed == counts

closer = Counter(outcome(r) for r in pairs if improvement(r, "dynamic") > 0)
assert closer == {"11": 77, "00": 62, "01": 32}
errors = [sum(r[a + "_correct"] == "0" for r in answers) for a in ("static", "dynamic")]
print("Errors", errors, "relative reduction", f"{1 - errors[1]/errors[0]:.1%}")
endo = [r for r in masks if r["dataset"] == "kvasir"]
mae = [mean(difference(r, a) for r in endo) for a in ("static", "full")]
print("Area MAE", mae, "relative reduction", f"{1 - mae[1]/mae[0]:.1%}")
corrected = [r for r in answers if r["dataset"] == "kvasir" and outcome(r) == "01"]
mid = median(improvement(r, "dynamic") for r in corrected)
example, = [r for r in corrected if improvement(r, "dynamic") == mid]
print("Median correction", mid, example["reference"], example["static_value"], example["dynamic_value"])
assert mid == 7334 and float(example["reference"]) == 34210
