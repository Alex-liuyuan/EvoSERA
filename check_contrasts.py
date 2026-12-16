"""Recompute the exploratory paired CT contrast and the two 3D subgroup tests.
Run with Python 3.10+ in this directory. No model or external service is used.
"""
from collections import Counter
import csv
import math
from pathlib import Path
import random
from statistics import mean

def rows(name):
    with (Path(__file__).parent / name).open(newline="") as stream:
        return list(csv.DictReader(stream))

def scans(name):
    data = rows(name)
    by_id = {(r['dataset'], r['case']): r for r in data}
    assert len(by_id) == len(data) == 38
    return by_id

def exact_sign_flip(x):
    # Count both tails. Fix the first sign by symmetry and traverse in Gray order.
    total = math.fsum(x)
    bound = abs(total) - 1e-11
    count = 1
    signs = [1] * len(x)
    for i in range(1, 1 << (len(x) - 1)):
        k = (i & -i).bit_length()
        signs[k] *= -1
        total += 2 * signs[k] * x[k]
        if i % 1024 == 0:
            total = math.fsum(a * b for a, b in zip(signs, x))
        count += abs(total) >= bound
    return count / (1 << (len(x) - 1))

def percentile(s, q):
    i, f = divmod(q * (len(s) - 1), 1)
    return s[int(i)] * (1-f) + s[int(i)+1] * f

def holm(p):
    out = {}
    prev = 0
    for i, name in enumerate(sorted(p, key=p.get)):
        prev = max(prev, min(1, (len(p)-i)*p[name]))
        out[name] = prev
    return out

a, b = scans("crossed_cases.csv"), scans("response_cases.csv")
assert a.keys() == b.keys()
tests = {}
for dataset in ['totalsegmentator', 'msd_liver']:
    ids = sorted((k for k in a if k[0] == dataset), key=lambda k: int(k[1]))
    assert all(a[k]['frozen'] == b[k]['frozen'] for k in ids)
    m = [float(a[k]['messages']) - float(a[k]['messages_one']) for k in ids]
    s = [float(b[k]['independent']) - float(b[k]['independent_one']) for k in ids]
    d = [u-v for u,v in zip(m,s)]
    rng = random.Random(20261215)
    boot = sorted(math.fsum(rng.choices(d,k=len(d))) / len(d) for _ in range(10000))
    tests[dataset] = exact_sign_flip(d)
    print(dataset, len(ids), 'message gain, independent gain, contrast', mean(m),mean(s),mean(d))
    print('positive, negative, CI, exact p', sum(t>0 for t in d), sum(t<0 for t in d),
          percentile(boot,0.025),percentile(boot,0.975),tests[dataset])
print('Holm two CT cohorts',holm(tests))

vqa = [r for r in rows("paired_vqa.csv") if r["measurable"]=="1"]
assert len(vqa) == len({r['case'] for r in vqa}) == 248
print(Counter(r["dataset"] for r in vqa))
overall = {}
for end in ('correct', 'rel10', 'rel15', 'rel20'):
    for subgroup in ['all','3D']:
        pairs = [(int(r['static_'+end]),int(r['dynamic_'+end])) for r in vqa
                 if (subgroup=='all' or 'kvasir' not in r['dataset'].lower()) and
                 (end=='correct' or float(r['reference'])>0)]
        wins, losses = pairs.count((0,1)),pairs.count((1,0))
        n = wins+losses
        p = min(1, 2*sum(math.comb(n,i) for i in range(min(wins,losses)+1))/(2**n))
        print(subgroup,end,len(pairs),list(map(sum,zip(*pairs))),wins,losses,p)
        if subgroup == 'all':
            overall[end]=p
print('Holm four pooled VQA rules',holm(overall))
