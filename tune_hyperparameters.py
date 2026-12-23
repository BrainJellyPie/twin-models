"""Choose the hyperparameters of Twins and of the total-error law on the 56 development datasets.
python tune_hyperparameters.py RAWDIR OUT.json
Objective: sum of the forecast error and the improvement error, averaged over datasets, on the first two samples of each dataset."""
import json
import os
import sys
import time

import numpy as np
from scipy.optimize import differential_evolution

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from twinlib import forecast as F
from twinlib.load import arrays, load

LAW = dict(mb=(0.1, 1.5, 1), sb=(0.1, 1.5, 1), pa=(0.3, 6, 1), pb=(0.15, 6, 1), gc=(0.1, 1, 0), bc=(1e-7, 3e-2, 1))
BOX = {"twins": dict(gv=(0.3, 1, 0), bv=(1e-4, 1, 1), p1=(1e-3, 0.9, 1), **LAW), "total_error_law": dict(LAW, mb=(0.1, 6, 1))}


def main(raw, out, which):
    R = load(f"{raw}/raw_development1_500", 500) + load(f"{raw}/raw_development2_500", 500)
    S = arrays(R, 500)
    a = S["sample"] < 2
    ids, inv = np.unique(S["did"], return_inverse=True)
    cut = lambda i: {k: (v[i] if isinstance(v, np.ndarray) and v.ndim and len(v) == len(a) else v) for k, v in S.items()}
    A, B, ia, ib = cut(a), cut(~a), inv[a], inv[~a]
    avg = lambda x, i: np.bincount(i, x, len(ids)) / np.bincount(i, minlength=len(ids))
    res = json.load(open(out)) if os.path.exists(out) else {}
    for m in which:
        box = BOX[m]
        f = (lambda X, h: F.twins(X, h=h)) if m == "twins" else (lambda X, h: F.total_error_law(X, h))
        dec = lambda x: {k: float(np.exp(v) if lg else v) for (k, (_, _, lg)), v in zip(box.items(), x)}
        bd = [(np.log(lo), np.log(hi)) if lg else (lo, hi) for lo, hi, lg in box.values()]
        runs = []
        for seed in (0, 1, 2):
            t, visited = time.time(), []

            def loss(x):
                P = f(A, dec(x))
                v = avg(F.score(P, A["tE"]) + F.score(P, A["tE"], True), ia)
                visited.append(v)
                return v.mean()
            r = differential_evolution(loss, bd, popsize=8, maxiter=30, mutation=(0.4, 0.9), recombination=0.8, seed=seed, polish=False, tol=0)
            M = np.array(visited)                                       # leave-one-dataset-out estimate over all visited values
            tot = M.sum(1)
            loo = np.mean([M[np.argmin(tot - M[:, k]), k] for k in range(len(ids))])
            P = f(B, dec(r.x))
            runs.append(dict(seed=seed, best=float(r.fun), loo=float(loo), forecast_error=float(avg(F.score(P, B["tE"]), ib).mean()),
                             improvement_error=float(avg(F.score(P, B["tE"], True), ib).mean()), h=dec(r.x), evals=len(M)))
            print(m, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in runs[-1].items() if k != "h"}, {k: float(f"{v:.3g}") for k, v in runs[-1]["h"].items()}, f"{time.time() - t:.0f}s", flush=True)
        b = min(runs, key=lambda r: r["best"])
        res[m] = dict(h={k: float(f"{v:.3g}") for k, v in b["h"].items()}, runs=runs)
    json.dump(res, open(out, "w"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3:] or list(BOX))
