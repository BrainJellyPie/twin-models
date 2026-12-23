"""Competing methods that learn the forecast from the curves of other datasets."""
import os

import numpy as np

LCDB = os.environ.get("LCDB_DIR", "lcdb")
LAD = np.arange(-8, 1)                                             # sample sizes in sqrt(2) steps relative to the largest


def lcdb_curves(cache):
    """Mean test-error curves of the learning-curve database LCDB: [curves, anchors 16 * sqrt(2)^k]."""
    f = f"{cache}/lcdb_curves.npz"
    if not os.path.exists(f):
        import pandas as pd
        d = pd.read_csv(f"{LCDB}/database-accuracy.csv", usecols=["openmlid", "learner", "size_train", "score_test"])
        d["k"] = np.rint(2 * np.log2(d.size_train / 16)).astype(int)
        d = d[np.abs(16 * 2 ** (d.k / 2) - d.size_train) < 1.0]
        g = d.groupby(["openmlid", "learner", "k"]).score_test.mean().unstack()
        np.savez(f, Y=1 - g.to_numpy(), did=g.index.get_level_values(0).to_numpy(), k=g.columns.to_numpy())
    Z = np.load(f)
    return Z["Y"], Z["did"]


def lcdb_model(cache, steps, exclude=(), seed=0):
    """Gradient boosting that maps nine consecutive points of a real curve and a horizon to the log change of the error."""
    import lightgbm as lgb
    Y, did = lcdb_curves(cache)
    keep = ~np.isin(did, list(exclude))
    Y, did = Y[keep], did[keep]
    X, y, g = [], [], []
    for a in range(0, Y.shape[1] - 10):
        W = Y[:, a:a + 9]
        ok = np.isfinite(W).all(1) & (W[:, -1] > 0.005)
        for st in range(1, min(12, Y.shape[1] - a - 9) + 1):
            t = Y[:, a + 8 + st]
            i = np.flatnonzero(ok & np.isfinite(t) & (t > 0.001))
            X.append(np.c_[np.log(np.maximum(W[i], 1e-3) / W[i, -1:])[:, :-1], np.log(W[i, -1]), np.full(len(i), st)])
            y.append(np.log(t[i] / W[i, -1]))
    X, y = np.concatenate(X), np.concatenate(y)
    m = lgb.LGBMRegressor(objective="l1", n_estimators=400, learning_rate=0.05, num_leaves=31, min_child_samples=100, subsample=0.7, subsample_freq=1,
                          colsample_bytree=0.8, random_state=seed, verbose=-1, n_jobs=1).fit(X, y)

    def f(E, top):
        """E relative to a scale on which 1 is the error of a constant forecast."""
        out = []
        for st in steps:
            Q = np.c_[np.log(E / E[:, -1:])[:, :-1], np.log(E[:, -1] * top), np.full(len(E), st)]
            out.append(E[:, -1] * np.exp(m.predict(Q)))
        return np.stack(out, 1)
    return f, len(y)


def pooled_linear(train, test, split):
    """Smith et al. (2012): final value = a x early value + b, fitted over all datasets for each target size, either for the error itself
    or separately for its shared and private parts, which are then added."""
    T = train["tE"].shape[1]
    out = np.zeros((len(test["E"]), T))
    for j in range(T):
        parts = [("E", train["E"][:, -1], train["tE"][:, j], test["E"][:, -1])] if not split else [
            ("C", train["C"][:, -1], train["tC"][:, j], test["C"][:, -1]), ("V", train["V"][:, 6], train["tE"][:, j] - train["tC"][:, j], test["V"][:, 6])]
        for _, a, b, q in parts:
            ok = np.isfinite(a) & np.isfinite(b)
            c = np.polyfit(a[ok], b[ok], 1)
            out[:, j] += np.polyval(c, q)
    return out


def meta(train, test, use_twins, seed=0):
    """Gradient boosting trained on the development datasets. The inputs are log ratios of the errors in the sample, with or without the two measured parts."""
    import lightgbm as lgb

    def feats(S, j):
        E, e = S["E"], S["E"][:, -1:]
        X = [np.log(E[:, :-1] / e), np.log(e), np.full((len(E), 1), np.log2(S["T"][j] / S["n"][-1]))]
        if use_twins:
            X += [np.log(np.maximum(S["V"], 1e-6) / e), np.log(np.maximum(S["C"], 1e-3 * e) / e)]
        return np.concatenate(X, 1)
    X, y = [], []
    for j in range(len(train["T"])):
        ok = np.isfinite(train["tE"][:, j])
        X.append(feats(train, j)[ok])
        y.append(np.log(train["tE"][ok, j] / train["E"][ok, -1]))
    X, y = np.concatenate(X), np.concatenate(y)
    P = [lgb.LGBMRegressor(objective="l1", n_estimators=250, learning_rate=0.04, num_leaves=8, min_child_samples=30, subsample=0.6, subsample_freq=1,
                           colsample_bytree=0.6, reg_lambda=5, random_state=seed + k, verbose=-1, n_jobs=1).fit(X, y) for k in range(5)]
    return np.stack([test["E"][:, -1] * np.exp(np.mean([p.predict(feats(test, j)) for p in P], 0)) for j in range(len(test["T"]))], 1)
