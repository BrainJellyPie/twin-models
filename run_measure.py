"""Train the models of all samples and store the held-out predictions and the test errors.
python run_measure.py development1|development2|test OFFSET N SAMPLES OUTDIR [dataset ids]"""
import os
import sys
import time
import zlib
from multiprocessing import Pool

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = "1"
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from twinlib import data as D
from twinlib.learners import LEARNERS
from twinlib.measure import measure_sample, test_errors

GROUP, OFF, N, SAMPLES, OUT = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
IDS = [int(x) for x in sys.argv[6].split(",")] if len(sys.argv) > 6 else dict(development1=D.DEVELOPMENT_1, development2=D.DEVELOPMENT_2, test=D.TEST)[GROUP]
KINDS = sys.argv[7].split(",") if len(sys.argv) > 7 else list(LEARNERS)
SIZES = [N * k for k in (1, 2, 4, 8, 16, 32) if k <= int(os.environ.get("MAXMULT", 32))]
_c = {}


def job(a):
    did, kind = a
    f = f"{OUT}/{did}_{kind}.npz"
    if os.path.exists(f):
        return f, 0.0, 0.0
    t0 = time.time()
    if did not in _c:
        _c.clear()
        _c[did] = D.dataset(did)
    X, y, name = _c[did]
    rng = np.random.default_rng([did, OFF])
    p = rng.permutation(len(y))
    nt = 3000 if len(y) >= 9000 else 2000 if len(y) >= 6500 else 1000
    te, pool = p[:nt], p[nt:]
    out = dict(name=name, did=did, kind=kind, N=N, nrow=len(y), ncol=X.shape[1], cls=int(did in D.CLS))
    A, B, C = [], [], []
    for s in range(SAMPLES):
        r = np.random.default_rng([did, OFF, 1, s])           # the same rows, splits and seeds for every learner
        q = r.choice(pool, N, False)
        a, b, c = measure_sample(kind, X[q], y[q], r)
        A.append(a), B.append(b), C.append(c)
    out.update(pred=np.stack(A), yt=np.stack(B), tr=np.stack(C))
    t1 = time.time()
    sz = [t for t in SIZES if t <= len(pool) and not (kind == "krr" and t > 16000)]
    T = test_errors(kind, X[pool], y[pool], X[te], y[te], sz, np.random.default_rng([did, OFF, 2, zlib.crc32(kind.encode())]),
              lambda t: 8 if t <= 2000 else 4 if t <= 8000 else 2)
    for t, (G, ov) in T.items():
        out[f"G{t}"], out[f"ov{t}"] = G, ov
    np.savez_compressed(f + ".tmp.npz", **out)
    os.replace(f + ".tmp.npz", f)
    return f, t1 - t0, time.time() - t1


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    t0 = time.time()
    jobs = [(d, k) for d in IDS for k in KINDS]
    tot = {}
    with Pool(2) as pool:
        for i, (f, a, b) in enumerate(pool.imap_unordered(job, jobs, chunksize=1)):
            k = f.split("_")[-1][:-4]
            tot.setdefault(k, []).append((a, b))
            print(f"{i + 1}/{len(jobs)} {os.path.basename(f)} {a + b:.1f}s | {time.time() - t0:.0f}s", flush=True)
    for k, v in tot.items():
        print(k, np.mean(v, 0).round(1))
