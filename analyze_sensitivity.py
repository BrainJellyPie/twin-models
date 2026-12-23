"""Sensitivity analyses -> results/sensitivity.json.  python analyze_sensitivity.py RAWDIR
orders       components of the private part with other sets of orders k in the kinship law
thresholds   four situations with other threshold values"""
import glob
import json
import os
import sys

import numpy as np
from scipy.optimize import nnls
from scipy.special import gammaln

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from twinlib import forecast as F
from twinlib.data import DEVELOPMENT_1
from twinlib.learners import LEARNERS

out, n0 = {}, 400
K = {}
for f in sorted(glob.glob(f"{sys.argv[1]}/raw_kin/*.npz")):
    z = np.load(f)
    if int(z["did"]) in DEVELOPMENT_1:
        K[int(z["did"]), str(z["kind"])] = z["D"].mean(0)
        rr = z["r"]
lC = lambda a, b: gammaln(a + 1) - gammaln(b + 1) - gammaln(a - b + 1)


def shares(orders):
    m, o = np.rint(rr * n0), np.array(orders)
    B = np.zeros((len(m), len(o)))
    for j, k in enumerate(o):
        B[m >= k, j] = np.exp(lC(m[m >= k], k) - lC(n0, k))
    A, r = np.c_[1 - B, np.ones(len(m))], {}
    for q in LEARNERS:
        X = []
        for (d, k), D in K.items():
            if k == q:
                x, _ = nnls(A, D)
                x = 100 * x / x.sum()
                X.append([x[:-1][o == 1].sum(), x[:-1][(o > 1) & (o < 4)].sum(), x[:-1][o >= 4].sum(), x[-1]])
        r[q] = np.mean(X, 0).tolist()
    return r


sets = {"paper": [1, 2, 3, 4, 6, 9, 13, 20, 40, 100], "all": list(range(1, 101)), "powers": [1, 2, 3, 4, 8, 16, 32, 64, 128], "short": [1, 2, 3, 5, 10, 30],
        "wide": [1, 2, 3, 4, 5, 7, 10, 15, 25, 60, 150, 300]}
R = {s: shares(o) for s, o in sets.items()}
out["orders"] = dict(sets=sets, shares=R, largest_change=max(float(np.abs(np.array(R[s][q]) - np.array(R["paper"][q])).max()) for s in sets for q in LEARNERS))
S = np.load(f"{HERE}/experiment_data_test.npy", allow_pickle=True).item()["S"]
Z = np.load(f"{HERE}/experiment_data_development.npy", allow_pickle=True).item()["S"]


def situations(X, a, b, c0):
    fr, p, c = X["V"][:, 6] / X["E"][:, 6], F.parts(X)["copying"], X["C"]
    fall, gain, eq = 1 - c[:, 6] / c[:, 2], 1 - X["tE"][:, 3] / X["tE"][:, 0], X["t4"][:, 0] / X["tE"][:, 2]
    ok = np.isfinite(gain) & np.isfinite(eq)
    M = [m & ok for m in ((fr >= a) & (p < b), (fr >= a) & (p >= b), (fr < a) & (fall >= c0), (fr < a) & (fall < c0))]
    row = lambda i: dict(n=int(i.sum()), rows=float(gain[i].mean()), ratio=float(np.median(eq[i])), better=float((eq[i] < 1).mean()))
    t = X["kind"] == "tree"
    return dict(situations=[row(i) for i in M], trees=row(M[0] & t), trees_all=int((t & ok).sum()))


L = [(0.3, 0.5, 0.1), (0.2, 0.5, 0.1), (0.4, 0.5, 0.1), (0.3, 0.3, 0.1), (0.3, 0.7, 0.1), (0.3, 0.5, 0.05), (0.3, 0.5, 0.15)]
out["thresholds"] = [dict(thresholds=l, **situations(S, *l)) for l in L]
out["trees"] = {g: {k: situations(X, *L[0])[k] for k in ("trees", "trees_all")} for g, X in (("test", S), ("development", Z))}
low = lambda X: int((X["E"][:, :8] - X["V"] < 0.01 * X["E"][:, :8]).sum())
out["floor"] = {g: dict(replaced=low(X), values=int(X["V"].size)) for g, X in (("test", S), ("development", Z))}
json.dump(out, open(f"{HERE}/results/sensitivity.json", "w"), indent=1)
print("largest change of a share", out["orders"]["largest_change"])
for l in out["thresholds"]:
    print(l["thresholds"], [(q["n"], round(100 * q["rows"], 1), round(q["ratio"], 2), round(100 * q["better"])) for q in l["situations"]])
print(out["trees"], out["floor"])
