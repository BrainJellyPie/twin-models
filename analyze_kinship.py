"""Kinship law, kinship correction and private fraction of the error -> results/kinship.json.  python analyze_kinship.py RAWDIR"""
import glob
import json
import os
import sys

import numpy as np
from scipy.optimize import nnls
from scipy.special import gammaln

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from twinlib.data import DEVELOPMENT_1
from twinlib.learners import LEARNERS
from twinlib.load import arrays, load
from twinlib.stats import boot, by_dataset
from scipy.stats import wilcoxon

RAW = sys.argv[1]
n0, ORD = 400, [1, 2, 3, 4, 6, 9, 13, 20, 40, 100]
lC = lambda a, b: gammaln(a + 1) - gammaln(b + 1) - gammaln(a - b + 1)


def basis(r):
    """C(m, k) / C(n, k): the weight of order k when m of n rows are shared (close to r^k)."""
    m = np.rint(np.asarray(r) * n0)
    B = np.zeros((len(m), len(ORD)))
    for j, k in enumerate(ORD):
        ok = m >= k
        B[ok, j] = np.exp(lC(m[ok], k) - lC(n0, k))
    return B


K = {}
for f in sorted(glob.glob(f"{RAW}/raw_kin/*.npz")):
    Z = np.load(f)
    if int(Z["did"]) in DEVELOPMENT_1:
        K[int(Z["did"]), str(Z["kind"])] = {k: Z[k] for k in Z.files}
r = next(iter(K.values()))["r"]
B = basis(r)
out = dict(r=r.tolist(), datasets=len({d for d, _ in K.keys()}), pairs=int(next(iter(K.values()))["D"].shape[0]), learners={})
fine = np.arange(0, n0 + 1, 4) / n0
for q in LEARNERS:
    cov, X, err, fit = [], [], [], []
    for (d, k), Z in K.items():
        if k != q:
            continue
        D = Z["D"].mean(0)
        # one scale V and non-negative orders: D(r) = V - sum_k w_k(r) V_k  ->  least squares in (V, V_k) with sum V_k <= V
        A = np.c_[1 - B, np.ones(len(r))]                          # D(r) = sum_k V_k (1 - w_k(r)) + V_seed
        x, _ = nnls(A, D)
        V = x.sum()
        cov.append(1 - D / V), X.append(x / V), fit.append(1 - (A @ x) / V)
        err.append(np.abs(D - A @ x).max() / V)
    cov, X = np.array(cov), np.array(X)
    # prediction test: fit on r = 0, 1/4, 1/2, 3/4, 1 and predict the four fractions in between
    a_, b_ = [0, 2, 4, 6, 8], [1, 3, 5, 7]
    pr, ob = [], []
    for (d, k), Z in K.items():
        if k == q:
            D = Z["D"].mean(0)
            A = np.c_[1 - B, np.ones(len(r))]
            x, _ = nnls(A[a_], D[a_])
            pr.append(1 - (A[b_] @ x) / x.sum()), ob.append(1 - D[b_] / x.sum())
    pr, ob = np.array(pr), np.array(ob)
    held = dict(r2=float(1 - ((pr - ob) ** 2).sum() / ((ob - ob.mean()) ** 2).sum()), mae=float(np.abs(pr - ob).mean()))
    out["learners"][q] = dict(held_out=held, common=cov.mean(0).tolist(), se=(cov.std(0, ddof=1) / np.sqrt(len(cov))).tolist(),
                              fit=(basis(fine) @ X[:, :-1].mean(0)).tolist(), additive=float(X[:, 0].mean()), low=float(X[:, 1:3].sum(1).mean()),
                              high=float(X[:, 3:-1].sum(1).mean()), seed=float(X[:, -1].mean()), max_misfit=float(np.mean(err)), datasets=len(cov),
                              r2=float(1 - ((cov - np.array(fit)) ** 2).sum() / ((cov - cov.mean()) ** 2).sum()))
out["fine"] = fine.tolist()

# estimate of the private part from the overlapping pair
S = arrays(load(f"{RAW}/raw_development1_500", 500), 500)
kin = 0.587
rec = {"No correction": [], "Division by 1 - r": [], "Kinship correction": []}
did, kd = [], []
for (d, k), Z in K.items():
    i = (S["did"] == d) & (S["kind"] == k)
    if not i.any():
        continue
    ref = Z["E"][7] - Z["C"][7]
    v = S["Dbig"][i]
    for nm, x in (("No correction", v), ("Division by 1 - r", v / (1 - kin)), ("Kinship correction", v / S["kappa"][i])):
        rec[nm].append(float(np.log(np.exp(np.mean(np.log(x))) / ref)))
    did.append(d), kd.append(k)
did = np.array(did)
out["recovery"] = {k: v for k, v in rec.items()}
out["recovery_kind"], out["recovery_did"] = kd, did.tolist()
out["recovery_mean_abs"] = {k: float(by_dataset(np.abs(v), did)[0].mean()) for k, v in rec.items()}
a = by_dataset(np.abs(rec["Kinship correction"]), did)[0]
out["recovery_p"] = {k: float(wilcoxon(by_dataset(np.abs(v), did)[0] - a).pvalue) for k, v in rec.items() if k != "Kinship correction"}

# private fraction of the error from 25 to 16,000 rows
big = [d for d in np.unique(S["did"]) if np.isfinite(S["tE"][(S["did"] == d) & (S["kind"] == "gbdt")][0, 5])]
sizes = np.r_[next(iter(K.values()))["n"], S["T"]].astype(int)
out["share_sizes"], out["share_datasets"], out["share"] = sizes.tolist(), len(big), {}
for q in LEARNERS:
    M = []
    for d in big:
        if (d, q) not in K:
            continue
        Z, i = K[d, q], np.flatnonzero((S["did"] == d) & (S["kind"] == q))[0]
        tV = S["tE"][i] - S["tC"][i]
        M.append(np.r_[(Z["E"] - Z["C"]) / Z["E"], tV / S["tE"][i]])
    M = np.array(M)
    out["share"][q] = dict(mean=np.nanmean(M, 0).tolist(), n=np.isfinite(M).sum(0).tolist(), se=(np.nanstd(M, 0, ddof=1) / np.sqrt(np.maximum(np.isfinite(M).sum(0), 1))).tolist())
json.dump(out, open(f"{HERE}/results/kinship.json", "w"), indent=1)
for q in LEARNERS:
    v = out["learners"][q]
    print(q, v["datasets"], {k: round(v[k], 3) for k in ("additive", "low", "high", "seed", "max_misfit", "r2")}, np.round(v["common"], 2))
print({q: out["learners"][q]["held_out"] for q in LEARNERS})
print(out["recovery_mean_abs"], out["recovery_p"], len(did))
for q in LEARNERS:
    print(q, np.round(out["share"][q]["mean"], 2), out["share"][q]["n"])
