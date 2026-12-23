"""Composition of the error -> results/composition.json.  python analyze_composition.py RAWDIR
ratio        change of the ratio D(r)/V and of the private part between 71 and 200 rows
reduction    contribution of the private part to the reduction in error from 500 to 4,000 rows
fraction     rank correlation of the private fraction with the reduction from an average of four models
families     spread of the 13 curve families at 16,000 rows"""
import glob
import json
import os
import sys

import numpy as np
from scipy.stats import spearmanr

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from twinlib.learners import LEARNERS
from twinlib.measure import plan

D = np.load(f"{HERE}/experiment_data_test.npy", allow_pickle=True).item()
S, P = D["S"], D["P"]
out = {}

plan_, sizes, kin = plan(500)
ix = {n: [j for j, q in enumerate(plan_) if q[0] == n] for n in sizes}
R = {}
for f in sorted(glob.glob(f"{sys.argv[1]}/raw_test_500/*.npz")):
    if f.endswith(".tmp.npz"):
        continue
    z = np.load(f)
    for p in z["pred"]:
        d2 = lambda a, b: ((p[:, a] - p[:, b]) ** 2).mean() / 2
        k, v = [], []
        for n in sizes[3:7]:
            tw = [j for j in ix[n] if plan_[j][2] == "twin"]
            sib = [j for j in ix[n] if plan_[j][2] == "sib"][0]
            v.append(np.mean([d2(a, b) for a in tw for b in tw if a < b]))
            k.append(d2(tw[0], sib) / v[-1])
        R.setdefault((str(z["kind"]), int(z["did"])), []).append((k, v))
K = np.array([np.mean([a for a, _ in r], 0) for r in R.values()])
V = np.array([np.exp(np.mean([np.log(np.maximum(b, 1e-12)) for _, b in r], 0)) for r in R.values()])
ch = lambda x: float(np.abs(np.log(x[:, 3] / x[:, 0])).mean())
out["ratio"] = dict(sizes=[int(sizes[3]), int(sizes[6])], pairs=len(K), ratio=ch(K), private=ch(V))

E, C, did, kind = S["tE"], S["tC"], S["did"], S["kind"]
out["reduction"] = {}
for q in LEARNERS:
    r = []
    for d in np.unique(did):
        i = np.flatnonzero((did == d) & (kind == q))[0]                # test errors are common to the samples of a dataset
        if np.isfinite(C[i, 3]) and np.isfinite(C[i, 0]) and E[i, 0] > E[i, 3]:   # datasets on which the error decreases
            v = E[i] - C[i]
            r.append((v[0] - v[3]) / (E[i, 0] - E[i, 3]))
    out["reduction"][q] = dict(median=float(np.median(r)), datasets=len(r))

fr, gain = S["V"][:, 6] / S["E"][:, 6], 1 - S["t4"][:, 0] / E[:, 0]
out["fraction"] = dict(rho=float(spearmanr(fr, gain)[0]), n=len(fr))
fam = ["Power law", "Power law + floor", "Shifted power law + floor", "Logarithm", "Inverse logarithm", "Exponential (2)", "Exponential (3)", "Stretched exponential (3)",
       "Stretched exponential (4)", "Weibull", "Vapor pressure", "Log power", "Morgan-Mercer-Flodin"]
G = np.stack([P[m][:, 5] for m in fam])[:, np.isfinite(E[:, 5])]
out["families"] = dict(quartiles=float(np.median(np.percentile(G, 75, 0) / np.percentile(G, 25, 0))), n=G.shape[1], families=len(fam))
json.dump(out, open(f"{HERE}/results/composition.json", "w"), indent=1)
print(json.dumps(out, indent=1))
