"""Sensitivity to the search ranges: hyperparameters chosen with wider ranges and a wider grid of exponents, scored on the test datasets.
python tune_wider_ranges.py -> results/wider_ranges.json   (reads experiment_data_development.npy and experiment_data_test.npy)"""
import json
import os
import sys

import numpy as np
from scipy.optimize import differential_evolution

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from twinlib import forecast as F
from twinlib.stats import by_dataset

_b = np.exp(np.linspace(np.log(0.03), np.log(6.0), 32))
F.BETA, F.PHI = [a.ravel()[:, None] for a in np.meshgrid(_b, F._p, indexing="ij")]
LAW = dict(mb=(0.03, 60, 1), sb=(0.05, 5, 1), pa=(0.1, 20, 1), pb=(0.03, 20, 1), gc=(0.05, 1, 0), bc=(1e-9, 1e-1, 1))
BOX = {"twins": dict(gv=(0.1, 1, 0), bv=(1e-6, 1, 1), p1=(1e-5, 0.9, 1), **LAW), "total_error_law": LAW}
S = np.load(f"{HERE}/experiment_data_development.npy", allow_pickle=True).item()["S"]
Y = np.load(f"{HERE}/experiment_data_test.npy", allow_pickle=True).item()["S"]
a = S["sample"] < 2
A = {k: (v[a] if isinstance(v, np.ndarray) and v.ndim and len(v) == len(a) else v) for k, v in S.items()}
out = {}
for m in BOX:
    f = (lambda X, h: F.twins(X, h=h)) if m == "twins" else (lambda X, h: F.total_error_law(X, h))
    box = BOX[m]
    dec = lambda x: {k: float(np.exp(v) if lg else v) for (k, (_, _, lg)), v in zip(box.items(), x)}
    bd = [(np.log(lo), np.log(hi)) if lg else (lo, hi) for lo, hi, lg in box.values()]
    loss = lambda x: sum(by_dataset(F.score(f(A, dec(x)), A["tE"], r), A["did"])[0].mean() for r in (False, True))
    r = min((differential_evolution(loss, bd, popsize=8, maxiter=40, mutation=(0.4, 0.9), recombination=0.8, seed=s, polish=False, tol=0) for s in (0, 1)), key=lambda r: r.fun)
    P = f(Y, dec(r.x))
    out[m] = dict(development=float(r.fun), h=dec(r.x), forecast_error=float(by_dataset(F.score(P, Y["tE"]), Y["did"])[0].mean()), improvement_error=float(by_dataset(F.score(P, Y["tE"], True), Y["did"])[0].mean()))
    print(m, out[m], flush=True)
json.dump(out, open(f"{HERE}/results/wider_ranges.json", "w"), indent=1)
