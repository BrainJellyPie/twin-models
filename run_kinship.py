"""Difference between two models whose training sets share a fraction r of their rows, and reference values of the private part.
python run_kinship.py OUTDIR [dataset ids]"""
import os
import sys
import time
from multiprocessing import Pool

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = "1"
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from twinlib import data as D
from twinlib.learners import LEARNERS, predict
from twinlib.measure import plan

OUT = sys.argv[1]
IDS = [int(x) for x in sys.argv[2].split(",")] if len(sys.argv) > 2 else D.DEVELOPMENT_1
SEED, n0, B = 7001, 400, 24
RS = np.arange(0, 9) / 8                                           # shared fraction; at r = 1 the two models differ in the seed


def job(a):
    did, kind = a
    f = f"{OUT}/{did}_{kind}.npz"
    if os.path.exists(f):
        return f, 0
    t0 = time.time()
    X, y, name = D.dataset(did, max_rows=60000)
    rng = np.random.default_rng([did, SEED])
    p = rng.permutation(len(y))
    te, pool = p[:1000], p[1000:]
    Dr, base = np.zeros((B, len(RS))), np.zeros(B)
    for b in range(B):
        q = rng.permutation(pool)[:2 * n0]
        S, O = q[:n0], q[n0:]
        s = rng.integers(1 << 30, size=len(RS) + 1)
        f0 = predict(kind, X[S], y[S], [X[te]], int(s[-1]))[0]
        for j, r in enumerate(RS):
            m = int(round(r * n0))
            z = np.r_[S[:m], O[:n0 - m]]
            Dr[b, j] = ((f0 - predict(kind, X[z], y[z], [X[te]], int(s[j]))[0]) ** 2).mean() / 2
    ref = {}
    for n in plan(500)[1]:
        K = 8
        G = []
        for rep in range(max(1, min(4, (len(pool) // (K * n))))):
            q = rng.permutation(pool)[:K * n]
            K_ = len(q) // n
            R = np.stack([y[te] - predict(kind, X[q[k * n:(k + 1) * n]], y[q[k * n:(k + 1) * n]], [X[te]], int(rng.integers(1 << 30)))[0] for k in range(K_)]).astype(float)
            g = R @ R.T / len(te)
            G.append([np.trace(g) / K_, (g.sum() - np.trace(g)) / K_ / (K_ - 1)])
        ref[n] = np.mean(G, 0)
    np.savez_compressed(f, name=name, did=did, kind=kind, r=RS, D=Dr, n=np.array(sorted(ref)), E=np.array([ref[k][0] for k in sorted(ref)]),
                        C=np.array([ref[k][1] for k in sorted(ref)]))
    return f, time.time() - t0


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    t0 = time.time()
    jobs = [(d, k) for d in IDS for k in LEARNERS]
    with Pool(2) as pool:
        for i, (f, a) in enumerate(pool.imap_unordered(job, jobs, chunksize=1)):
            print(f"{i + 1}/{len(jobs)} {os.path.basename(f)} {a:.1f}s | {time.time() - t0:.0f}s", flush=True)
