"""Seven learners with one interface: predict(kind, X, y, [query sets], seed) -> [predictions]."""
import warnings

import numpy as np

warnings.filterwarnings("ignore")
LEARNERS = ("tree", "mlp", "knn", "gbdt", "rf", "krr", "ridge")
NAMES = dict(tree="Decision tree", mlp="Neural network", knn="Nearest neighbors", gbdt="Gradient boosting", rf="Random forest",
             krr="Kernel regression", ridge="Linear model")


def _mlp(X, y, Q, seed, H=32, steps=300, lr=0.02, wd=1e-3):
    """One hidden tanh layer, full-batch Adam with a decaying step."""
    r = np.random.default_rng(seed)
    one = lambda A: np.c_[np.clip(A, -4, 4), np.ones(len(A), np.float32)].astype(np.float32)
    X = one(X)
    W = (r.normal(size=(X.shape[1], H)) / np.sqrt(X.shape[1])).astype(np.float32)
    v = (r.normal(size=H) / np.sqrt(H)).astype(np.float32)
    P, f32 = [W, v, np.float32(y.mean())], np.float32
    M, V = [0 * p for p in P], [0 * p for p in P]
    for t in range(1, steps + 1):
        h = np.tanh(X @ P[0])
        d = (h @ P[1] + P[2] - y) / f32(len(y))
        G = [X.T @ (np.outer(d, P[1]) * (1 - h * h)) + f32(wd) * P[0], h.T @ d + f32(wd) * P[1], d.sum()]
        s = f32(lr * (1 - t / steps) ** 0.5)
        for i in range(3):
            M[i] = f32(0.9) * M[i] + f32(0.1) * G[i]
            V[i] = f32(0.99) * V[i] + f32(0.01) * G[i] * G[i]
            P[i] = P[i] - s * (M[i] / f32(1 - 0.9 ** t) / (np.sqrt(V[i] / f32(1 - 0.99 ** t)) + f32(1e-8)))
    return [np.tanh(one(q) @ P[0]) @ P[1] + P[2] for q in Q]


def _sq(A, B):
    D = A @ B.T
    D *= -2
    D += (A * A).sum(1)[:, None]
    D += (B * B).sum(1)[None]
    return np.maximum(D, 0, out=D)


def predict(kind, X, y, Q, seed):
    n, p = X.shape
    if kind == "ridge":
        m, mu = y.mean(), X.mean(0)
        A = (X - mu).astype(float)
        w = np.linalg.solve(A.T @ A + np.eye(p), A.T @ (y - m)).astype(np.float32)
        return [(q - mu) @ w + m for q in Q]
    if kind == "knn":
        k = min(3, n)
        out = []
        for q in Q:
            r = []
            for s in range(0, len(q), 1000):
                i = np.argpartition(_sq(q[s:s + 1000], X), k - 1, 1)[:, :k]
                r.append(y[i].mean(1))
            out.append(np.concatenate(r))
        return out
    if kind == "krr":
        from scipy.linalg import cho_factor, cho_solve
        g, m = np.float32(0.3 / p), y.mean()
        ker = lambda A: np.exp(np.multiply(_sq(A, X), -g), dtype=np.float32)
        K = ker(X)
        K[np.diag_indices(n)] += np.float32(0.5)
        a = cho_solve(cho_factor(K, lower=True, overwrite_a=True, check_finite=False), (y - m).astype(np.float32), check_finite=False)
        del K
        return [ker(q) @ a + m for q in Q]
    if kind == "mlp":
        return _mlp(X, y, Q, seed)
    if kind == "tree":
        from sklearn.tree import DecisionTreeRegressor
        f = DecisionTreeRegressor(min_samples_leaf=3, random_state=seed).fit(X, y)
        return [f.predict(q) for q in Q]
    if kind == "rf":
        from sklearn.ensemble import RandomForestRegressor
        f = RandomForestRegressor(50, max_features=1 / 3, min_samples_leaf=2, random_state=seed, n_jobs=1).fit(X, y)
        return [f.predict(q) for q in Q]
    if kind == "gbdt":
        import lightgbm as lgb
        f = lgb.train(dict(objective="regression", learning_rate=0.08, num_leaves=8, min_data_in_leaf=5, min_data_in_bin=1, verbosity=-1,
                           num_threads=1, feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, seed=seed, force_col_wise=True),
                      lgb.Dataset(X, y, free_raw_data=True), 100)
        return [f.predict(q, num_threads=1) for q in Q]
    raise ValueError(kind)
