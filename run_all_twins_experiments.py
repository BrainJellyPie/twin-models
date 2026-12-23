"""Forecasts of all methods and scores on the 23 test datasets -> results/forecasting.json.
python run_all_twins_experiments.py RAWDIR   (RAWDIR holds raw_development1_500, raw_development2_500 and raw_test_500 from run_measure.py)"""
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from twinlib import curves as Cv, forecast as F, learned as L
from twinlib.load import arrays, load
from twinlib.stats import by_dataset, compare

OURS = "Twins"
KIN = 0.587


def take(S, i):
    m = len(S["E"])
    return {k: (v[i] if isinstance(v, np.ndarray) and v.ndim and len(v) == m else v) for k, v in S.items()}


def ablations(S):
    lower = lambda k: dict(S, V=np.c_[S["V"][:, :7], S["Dbig"] / k])
    return {
        "(total-error law)": F.total_error_law(S),
        "(averaging type only)": F.twins(S, learner_type=0),
        "(copying type only)": F.twins(S, learner_type=1),
        "(disjoint pairs only)": F.twins(S, nv=7),
        "(no correction)": F.twins(lower(1.0)),
        "(division by 1 - r)": F.twins(lower(1 - KIN)),
    }


def forecasts(S, development, cache, log=print):
    n, E, T = S["n"], S["E"], S["T"]
    s, q = n / n[-1], T / n[-1]
    c = lambda P: Cv.clip(P, E)
    out = {OURS: F.twins(S)}
    out.update(ablations(S))
    t = time.time()
    fam, cost = Cv.fit_families(s, E, q)
    names = list(fam)
    log("families", round(time.time() - t, 1))
    lab = dict(pow2="Power law", pow3="Power law + floor", log2="Logarithm", exp2="Exponential (2)", exp3="Exponential (3)", ilog2="Inverse logarithm",
               vap3="Vapor pressure", expp3="Stretched exponential (3)", logpow3="Log power", mmf4="Morgan-Mercer-Flodin", wbl4="Weibull",
               exp4="Stretched exponential (4)", pow4="Shifted power law + floor")
    for k in names:
        out[lab[k]] = c(fam[k])
    A = np.stack([c(fam[k]) for k in names], 1)                       # [cases, families, targets]
    out["Median of 13 families"] = np.median(A, 1)
    kk = np.array([Cv.FAMILIES[k][1] for k in names])
    bic = len(s) * np.log(np.stack([cost[k] for k in names], 1) / len(s) + 1e-8) + kk * np.log(len(s))
    w = np.exp(-0.5 * (bic - bic.min(1, keepdims=True)))
    w /= w.sum(1, keepdims=True)
    out["Bayesian average of families"] = np.exp((w[:, :, None] * np.log(A)).sum(1))
    f2, _ = Cv.fit_families(s[:-2], E[:, :-2], s[-2:], restarts=8, seed=1)
    back = np.stack([np.abs(np.log(np.clip(np.nan_to_num(f2[k], nan=1e3), 1e-4, 1e3) / E[:, -2:])).mean(1) for k in names], 1)
    out["Best family, held-out sizes"] = A[np.arange(len(E)), back.argmin(1)]
    out["Power law, floor >= 0"] = c(Cv.nnls_law(s, E, 1 / E, q)[0])
    out["Inverse square root"] = c(Cv.inverse_root(s, E, q))
    out["Last observed error"] = np.repeat(E[:, -1:], len(q), 1)
    out["Local slope"] = c(Cv.last_slope(s, E, q))
    out["Piecewise power law"] = c(Cv.piecewise_power(s, E, q))
    out["Gaussian process"] = c(Cv.gp(s, E, q))
    out["Joint fit, training and held-out"] = c(Cv.cortes(s, E, S["Tr"], q))
    t = time.time()
    P, info = Cv.lcpfn_posterior(n, E, T)
    out["LC-PFN prior"] = c(P)
    log("LC-PFN prior", info, round(time.time() - t, 1))
    out["Pooled linear, total error"] = c(L.pooled_linear(development, S, False))
    out["Pooled linear, two parts"] = c(L.pooled_linear(development, S, True))
    ids = np.unique(np.r_[development["did"], S["did"]])
    f, m = L.lcdb_model(cache, 2 * np.log2(q), exclude=ids)
    log("LCDB training windows", m)
    # a constant forecast has error 1 for a standardised target; class errors in LCDB live on [0, 1] with about 0.5 for a constant forecast
    out["Boosting on LCDB"] = c(f(E, 0.5))
    out["Boosting on development data"] = c(L.meta(development, S, False))
    out["(boosting on development data, with twins)"] = c(L.meta(development, S, True))
    return out


def average_forecasts(S, single):
    """Error of the average of four models that were trained separately. Curve fitters see the averaged error only up to M/4 rows,
    where four disjoint sets exist; the other methods multiply the forecast for one model by the ratio of the two errors measured there."""
    n, A, q = S["n"][:5], S["A"], S["T"] / S["n"][4]
    s = n / n[-1]
    c = lambda P: Cv.clip(P, A)
    out = {OURS: F.twins(S, K=4)}
    fam, _ = Cv.fit_families(s, A, q, seed=2)
    B = np.stack([c(fam[k]) for k in fam], 1)
    out["Median of 13 families"] = np.median(B, 1)
    out["Power law"] = c(fam["pow2"])
    out["Power law, floor >= 0"] = c(Cv.nnls_law(s, A, 1 / A, q)[0])
    out["Gaussian process"] = c(Cv.gp(s, A, q))
    r = A[:, -1:] / S["E"][:, [4]]
    for m in ("Power law, floor >= 0", "Median of 13 families", "Gaussian process", "Boosting on development data", "LC-PFN prior", "Last observed error"):
        out[m + ", scaled"] = single[m] * r
    out["(total-error law), scaled"] = single["(total-error law)"] * r
    return out


def selection(S, P):
    """Choice of the learner for the largest size of the dataset; excess error = error of the chosen learner / lowest error - 1."""
    out = {m: [] for m in P}
    out["Lowest error in the sample"] = []
    did, hit = [], {m: [] for m in out}
    for d in np.unique(S["did"]):
        for s in np.unique(S["sample"]):
            i = np.flatnonzero((S["did"] == d) & (S["sample"] == s))
            j = np.flatnonzero(np.isfinite(S["tE"][i]).all(0))[-1]
            t = S["tE"][i, j]
            for m in out:
                k = np.argmin(S["E"][i, -1] if m == "Lowest error in the sample" else P[m][i, j])
                out[m].append(t[k] / t.min() - 1)
                hit[m].append(float(k == t.argmin()))
            did.append(d)
    return {k: np.array(v) for k, v in out.items()}, {k: np.array(v) for k, v in hit.items()}, np.array(did)


def main(raw):
    t0 = time.time()
    D = arrays(load(f"{raw}/raw_development1_500", 500) + load(f"{raw}/raw_development2_500", 500), 500)
    S = arrays(load(f"{raw}/raw_test_500", 500), 500)
    print("cases", len(D["E"]), len(S["E"]), "datasets", len(set(D["did"])), len(set(S["did"])))
    res = {}
    for g, X in (("test", S), ("development", D)):
        if g == "development":
            P = {OURS: F.twins(X), **ablations(X)}
        else:
            P = forecasts(X, D, raw)
        abl = tuple(m for m in P if m.startswith("("))
        out = {}
        for nm, rel in (("forecast_error", False), ("improvement_error", True)):
            sc = {m: F.score(p, X["tE"], rel) for m, p in P.items()}
            out[nm], T = compare(sc, X["did"], OURS, abl)
            out[nm + "_datasets"] = {m: v.tolist() for m, v in T.items()}
            by = {}
            for m, p in P.items():
                e = np.abs(np.log(p / X["tE"]) - (np.log(p / X["tE"])[:, :1] if rel else 0))
                by[m] = [float(np.nanmean(by_dataset(e[:, j], X["did"])[0])) for j in range(e.shape[1])]
            out[nm + "_by_size"] = by
            far = np.array([d for d in np.unique(X["did"]) if np.isfinite(X["tE"][(X["did"] == d) & (X["kind"] == "gbdt")]).all()])
            z = np.isin(X["did"], far)                               # datasets with test errors at every size
            out[nm + "_by_size_long"] = {m: [float(np.nanmean(by_dataset(e[z, j], X["did"][z])[0])) for j in range(6)]
                                            for m, e in ((m, np.abs(np.log(p / X["tE"]) - (np.log(p / X["tE"])[:, :1] if rel else 0))) for m, p in P.items())}
            out["long_datasets"] = int(len(far))
        out["order"] = [str(X["name"][X["did"] == d][0]) for d in np.unique(X["did"])]
        out["ids"] = np.unique(X["did"]).tolist()
        out["by_learner"] = {m: {k: float(F.score(p, X["tE"])[X["kind"] == k].mean()) for k in np.unique(X["kind"])} for m, p in P.items()}
        if g == "test":
            PA = average_forecasts(X, P)
            ok = np.isfinite(X["t4"][:, 1])
            Y = take(X, ok)
            sc = {m: F.score(p[ok], Y["t4"]) for m, p in PA.items()}
            out["average"], T = compare(sc, Y["did"], OURS, tuple(m for m in PA if m.startswith("(")))
            out["average_datasets"] = {m: v.tolist() for m, v in T.items()}
            rg, hit, sd = selection(X, P)
            out["selection"], _ = compare(rg, sd, OURS, abl)
            out["selection_correct"] = {m: float(by_dataset(v, sd)[0].mean()) for m, v in hit.items()}
            np.save(f"{HERE}/experiment_data_test.npy", dict(S=X, P=P, PA=PA), allow_pickle=True)
        else:
            np.save(f"{HERE}/experiment_data_development.npy", dict(S=X, P=P), allow_pickle=True)
        res[g] = out
    json.dump(res, open(f"{HERE}/results/forecasting.json", "w"), indent=1)
    print(f"{time.time() - t0:.0f}s")
    return res


if __name__ == "__main__":
    main(sys.argv[1])
