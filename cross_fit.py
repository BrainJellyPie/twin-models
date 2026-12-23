"""Five folds over all 79 datasets -> results/cross_fit.json.  python cross_fit.py RAWDIR
In every fold, the hyperparameters and all models learned from the 79 datasets are fitted on the other four folds."""
import json
import os
import sys
import time

import numpy as np
from scipy.optimize import differential_evolution

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import run_all_twins_experiments as R
from tune_hyperparameters import BOX
from twinlib import forecast as F, learned as L
from twinlib import curves as Cv
from twinlib.load import arrays, load
from twinlib.stats import by_dataset, compare


def tune(S, m, seed=0):
    """Same objective as tune_hyperparameters.py, on the first two samples of the given datasets."""
    A = R.take(S, np.flatnonzero(S["sample"] < 2))
    ids, inv = np.unique(A["did"], return_inverse=True)
    n, box = np.bincount(inv), BOX[m]
    f = (lambda h: F.twins(A, h=h)) if m == "twins" else (lambda h: F.total_error_law(A, h))
    dec = lambda x: {k: float(np.exp(v) if lg else v) for (k, (_, _, lg)), v in zip(box.items(), x)}
    bd = [(np.log(lo), np.log(hi)) if lg else (lo, hi) for lo, hi, lg in box.values()]

    def loss(x):
        P = f(dec(x))
        return (np.bincount(inv, F.score(P, A["tE"]) + F.score(P, A["tE"], True)) / n).mean()
    return dec(differential_evolution(loss, bd, popsize=6, maxiter=22, mutation=(0.4, 0.9), recombination=0.8, seed=seed, polish=False, tol=0).x)


def main(raw):
    t0 = time.time()
    G = [load(f"{raw}/raw_{g}_500", 500) for g in ("development1", "development2", "test")]
    grp = np.concatenate([[i] * len(g) for i, g in enumerate(G)])
    S = arrays(sum(G, []), 500)
    fold = {}
    r = np.random.default_rng(5)
    for i in range(3):                                               # folds balanced over the three groups of datasets
        for k, d in enumerate(r.permutation(np.unique(S["did"][grp == i]))):
            fold[int(d)] = k % 5
    fo = np.array([fold[int(d)] for d in S["did"]])
    P = None
    old = f"{raw}/lcpfn_79.npy"
    if os.path.exists(old):                                          # stored forecasts of the LC-PFN prior
        q = np.load(old)
        Cv.lcpfn_posterior = lambda n, E, T, **k: (q, "stored")
    P = R.forecasts(S, S, raw)                                       # methods without hyperparameters from the folds
    np.save(old, P["LC-PFN prior"])
    H = []
    for k in range(5):
        te, tr = np.flatnonzero(fo == k), np.flatnonzero(fo != k)
        A, B = R.take(S, tr), R.take(S, te)
        h, h1 = tune(A, "twins"), tune(A, "total_error_law")
        H.append(dict(twins=h, total_error_law=h1))
        c = lambda x: Cv.clip(x, B["E"])
        P["Twins"][te], P["(total-error law)"][te] = F.twins(B, h=h), F.total_error_law(B, h1)
        P["(averaging type only)"][te], P["(copying type only)"][te], P["(disjoint pairs only)"][te] = F.twins(B, h=h, learner_type=0), F.twins(B, h=h, learner_type=1), F.twins(B, h=h, nv=7)
        P["Pooled linear, total error"][te] = c(L.pooled_linear(A, B, False))
        P["Pooled linear, two parts"][te] = c(L.pooled_linear(A, B, True))
        P["Boosting on development data"][te] = c(L.meta(A, B, False))
        P["(boosting on development data, with twins)"][te] = c(L.meta(A, B, True))
        print("fold", k, len(set(B["did"])), {a: float(f"{b:.3g}") for a, b in h.items()}, f"{time.time() - t0:.0f}s", flush=True)
    P["Boosting on the other folds"], P["(boosting on the other folds, with twins)"] = P.pop("Boosting on development data"), P.pop("(boosting on development data, with twins)")
    for m in ("(no correction)", "(division by 1 - r)"):
        P.pop(m)
    abl = tuple(m for m in P if m.startswith("("))
    out = dict(hyperparameters=H, ids=np.unique(S["did"]).tolist())
    out["group"] = [int(grp[S["did"] == d][0]) for d in np.unique(S["did"])]
    for nm, rel in (("forecast_error", False), ("improvement_error", True)):
        out[nm], T = compare({m: F.score(p, S["tE"], rel) for m, p in P.items()}, S["did"], "Twins", abl)
        out[nm + "_datasets"] = {m: v.tolist() for m, v in T.items()}
        far = np.array([d for d in np.unique(S["did"]) if np.isfinite(S["tE"][(S["did"] == d) & (S["kind"] == "gbdt")]).all()])
        z = np.isin(S["did"], far)
        e = {m: np.abs(np.log(p / S["tE"]) - (np.log(p / S["tE"])[:, :1] if rel else 0)) for m, p in P.items()}
        out[nm + "_by_size_long"] = {m: [float(np.nanmean(by_dataset(x[z, j], S["did"][z])[0])) for j in range(6)] for m, x in e.items()}
        out["long_datasets"] = int(len(far))
        print(nm, *[f"{m} {v['mean']:.4f} {v.get('holm', v.get('p', 0)):.2g}" for m, v in sorted(out[nm].items(), key=lambda t: t[1]["mean"])][:14], sep="\n   ")
    json.dump(out, open(f"{HERE}/results/cross_fit.json", "w"), indent=1)
    np.save(f"{HERE}/experiment_data_cross_fit.npy", dict(P=P, fold=fold), allow_pickle=True)
    print(f"{time.time() - t0:.0f}s")


if __name__ == "__main__":
    main(sys.argv[1])
