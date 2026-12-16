"""Export aggregate statistics from the accompanying coded supplement."""
import csv
from collections import Counter
from pathlib import Path
from statistics import mean
import sys

def read(root, name):
    with (root / name).open(newline="") as f:
        return list(csv.DictReader(f))

def write(out, name, rows):
    with (out / name).open("w", newline="") as f:
        csv.writer(f, lineterminator="\n").writerows(rows)

def export(root, out):
    out.mkdir(parents=True, exist_ok=True)
    answers = [r for r in read(root, 'paired_vqa.csv') if r['measurable'] == '1']
    assert len(answers) == 248
    groups = ['kvasir', 'msd_liver', 'msd_hippocampus']
    assert {r['dataset'] for r in answers} == set(groups)
    cells = [['dataset', 'both_correct', 'corrected', 'lost', 'both_wrong']]
    for d in groups:
        counts = Counter(r['static_correct'] + r['dynamic_correct'] for r in answers if r['dataset'] == d)
        cells.append([d, *(counts[k] for k in ('11','01','10','00'))])
    write(out, 'transitions.csv', cells)
    area = [r for r in read(root, 'e4_masks.csv') if r['dataset'] == 'kvasir']
    errors = [sum(abs(float(r[k]) - float(r['reference'])) for r in area)
              for k in ('static_value', 'full_value')]
    write(out, 'area.csv', [['images','static_total_abs_px','full_total_abs_px'],[len(area), *errors]])
    records = [['dataset','split','scans','wins','independent','messages']]
    controls = read(root, 'response_cases.csv')
    messages = read(root, 'crossed_cases.csv')
    held = read(root, 'holdout_cases.csv')
    for d in ['totalsegmentator', 'msd_liver']:
        for split in ['validation', 'holdout']:
            if split == 'validation':
                a,b = [{r['case']:float(r[key]) for r in rows if r['dataset'] == d}
                       for rows,key in [(controls,'independent'),(messages,'messages')]]
            else:
                a,b = [{r['case']:float(r['mean']) for r in held if r['dataset'] == d
                        and r['method'] == key and r['metric'] == 'positive_dice'}
                       for key in ['independent','messages']]
            assert a.keys() == b.keys() and a
            records.append([d, split, len(a), sum(b[k]>a[k] for k in a), mean(a.values()), mean(b.values())])
    write(out, 'ct.csv', records)

if __name__ == '__main__':
    export(Path(sys.argv[1]), Path(sys.argv[2]))
