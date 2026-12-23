"""Data preparation with statistics from the 500 rows of the sample alone (Supplementary Note 5).  python run_sample_preparation.py OUTDIR"""
import os
import sys
import time
import zlib
from multiprocessing import Pool

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = "1"
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from twinlib import data as D
from twinlib.learners import LEARNERS
from twinlib.measure import measure_sample, test_errors

OFF, N = 777, 500
_c = {}


def prepare(did, max_rows=100000, onehot_max=12):
    """Same preparation as twinlib/data.dataset, with every statistic taken from the rows of the sample."""
    T, m = D.raw(did)
    t = m["target"]
    T = T.dropna(subset=[t])
    if len(T) > max_rows:
        T = T.sample(max_rows, random_state=0)
    n = len(T)
    p = np.random.default_rng([did, OFF]).permutation(n)
    nt = 3000 if n >= 9000 else 2000 if n >= 6500 else 1000
    te, pool = p[:nt], p[nt:]
    q = np.random.default_rng([did, OFF, 1, 0]).choice(pool, N, False)       # first sample
    y, X, cols = T[t], T.drop(columns=[t]), []
    for c in X.columns:
        s = X[c]
        if s.dtype.name in ("category", "object", "string", "bool", "str") or not pd.api.types.is_numeric_dtype(s):
            k = s.astype(str)
            num = pd.to_numeric(k, errors="coerce")
            nq = num.iloc[q]
            if nq.notna().mean() > 0.95 and nq.nunique() > 2:
                cols.append(num.fillna(nq.median()).to_numpy(float)); continue
            v = k.iloc[q].value_counts()
            if len(v) == 2:
                cols.append((k == v.index[0]).to_numpy(float))
            elif len(v) <= onehot_max:
                cols += [(k == u).to_numpy(float) for u in v.index]
            else:
                cols.append(k.map(v).fillna(0).to_numpy(float))
        else:
            a = s.to_numpy(float)
            aq = a[q][np.isfinite(a[q])]
            cols.append(np.where(np.isfinite(a), a, np.median(aq) if len(aq) else 0.0))
    X = np.stack(cols, 1)
    X = X[:, X[q].std(0) > 0]
    if int(did) in D.TEST_MULTICLASS:
        lv = sorted(y.astype(str).unique())
        y = y.astype(str).isin(lv[:len(lv) // 2]).to_numpy(float)
    elif y.nunique() == 2:
        y = (y.astype(str) == sorted(y.astype(str).unique())[1]).to_numpy(float)
    else:
        y = pd.to_numeric(y.astype(str), errors="coerce").to_numpy(float)
        a = y[q]
        z = (a - a.mean()) / a.std()
        if (z ** 3).mean() > 2:
            sh = np.median(a - a.min()) * 0.1 + 1e-9 - a.min() if a.min() <= 0 else 0.0
            y = np.log(np.maximum(y + sh, (a + sh).min()))                    # values below the smallest outcome of the sample take its value
    X = np.clip((X - X[q].mean(0)) / X[q].std(0), -5, 5).astype(np.float32)
    return X, ((y - y[q].mean()) / y[q].std()).astype(np.float32), m["name"], te, pool, q


def job(a):
    did, kind = a
    f = f"{OUT}/{did}_{kind}.npz"
    if os.path.exists(f):
        return f, 0.0
    t0 = time.time()
    if did not in _c:
        _c.clear()
        _c[did] = prepare(did)
    X, y, name, te, pool, q = _c[did]
    r = np.random.default_rng([did, OFF, 1, 0])
    assert np.array_equal(r.choice(pool, N, False), q)
    A, B, C = measure_sample(kind, X[q], y[q], r)
    sz = [N * k for k in (1, 2, 4, 8, 16, 32) if N * k <= len(pool) and not (kind == "krr" and k == 32)]
    T = test_errors(kind, X[pool], y[pool], X[te], y[te], sz, np.random.default_rng([did, OFF, 2, zlib.crc32(kind.encode())]),
              lambda t: 8 if t <= 2000 else 4 if t <= 8000 else 2)
    out = dict(name=name, did=did, kind=kind, N=N, nrow=len(y), ncol=X.shape[1], cls=int(did in D.CLS), pred=A[None], yt=B[None], tr=C[None])
    for t, (G, ov) in T.items():
        out[f"G{t}"], out[f"ov{t}"] = G, ov
    np.savez_compressed(f + ".tmp.npz", **out)
    os.replace(f + ".tmp.npz", f)
    return f, time.time() - t0


if __name__ == "__main__":
    OUT = sys.argv[1]
    os.makedirs(OUT, exist_ok=True)
    t0 = time.time()
    jobs = [(d, k) for d in D.TEST for k in LEARNERS]
    with Pool(2) as pool_:
        for i, (f, a) in enumerate(pool_.imap_unordered(job, jobs, chunksize=1)):
            print(f"{i + 1}/{len(jobs)} {os.path.basename(f)} {a:.1f}s | {time.time() - t0:.0f}s", flush=True)
else:
    OUT = sys.argv[1] if len(sys.argv) > 1 else "."
