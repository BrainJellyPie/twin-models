"""Convolutional and fully connected networks on four image datasets, evaluated with the Brier score over ten classes.
python run_images.py OFFSET N SAMPLES OUTDIR"""
import os
import sys
import time
from multiprocessing import get_context

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = "1"
os.environ["XLA_FLAGS"] = "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from twinlib import data as D
from twinlib.measure import plan

SETS = {554: ("MNIST", 28, 1), 40996: ("Fashion-MNIST", 28, 1), 41081: ("SVHN", 32, 3), 40927: ("CIFAR-10", 32, 3)}
_fit = {}


def images(did):
    f = f"{D.CACHE}/img_{did}.npz"
    if not os.path.exists(f):
        T, m = D.raw(did)
        if len(T) > 42000 and SETS[did][2] == 3:                     # random subset of 42,000 color images
            T = T.sample(42000, random_state=0)
        y = T[m["target"]].astype(str).astype(float).astype(np.int32).to_numpy()
        y = y % 10                                                   # SVHN stores the digit 0 as class 10
        X = T.drop(columns=[m["target"]]).to_numpy(np.uint8)
        _, s, c = SETS[did]
        np.savez(f, X=X.reshape(-1, c, s, s).transpose(0, 2, 3, 1), y=y)
    Z = np.load(f)
    X = Z["X"].astype(np.float32) / 255
    return (X - X.mean()) / X.std(), Z["y"]


def steps_of(n):
    return int(17 * np.sqrt(n))


def fit_predict(kind, X, y, Q, seed):
    """Adam on the cross-entropy, batches of 64, 17 sqrt(n) steps, linearly decaying rate."""
    import jax
    import jax.numpy as jnp
    n, T, bs = len(y), steps_of(len(y)), min(64, len(y))
    c, side = X.shape[-1], X.shape[1]

    # convolutions written as matrix products: 5x5 filters with stride 2 (patches gathered by index), then 2x2 filters with stride 2
    h1 = (side - 4 + 1) // 2 if side % 2 == 0 else (side - 3) // 2
    h1 -= h1 % 2
    o = np.arange(h1) * 2
    ix = ((o[:, None, None, None] + np.arange(5)[None, None, :, None]) * side + (o[None, :, None, None] + np.arange(5)[None, None, None, :])).reshape(h1 * h1, 25)
    ix = (ix[..., None] * c + np.arange(c)).reshape(h1 * h1, 25 * c)
    h2 = h1 // 2

    def net(p, x):
        x = x.reshape(len(x), -1)
        if kind == "cnn":
            h = jax.nn.relu(x[:, ix] @ p[0] + p[1])                 # [batch, h1 * h1, 16]
            h = h.reshape(-1, h2, 2, h2, 2, 16).transpose(0, 1, 3, 2, 4, 5).reshape(-1, h2 * h2, 64)
            h = jax.nn.relu(h @ p[2] + p[3]).reshape(len(x), -1)    # [batch, h2 * h2 * 32]
            h = jax.nn.relu(h @ p[4] + p[5])
            return h @ p[6] + p[7]
        h = jax.nn.relu(x @ p[0] + p[1])
        return h @ p[2] + p[3]

    def init(k):
        g = lambda k, s, f: jax.random.normal(k, s, jnp.float32) * np.float32(np.sqrt(2 / f))
        z = lambda s: jnp.zeros(s, jnp.float32)
        k = jax.random.split(k, 4)
        if kind == "cnn":
            q = h2 * h2 * 32
            return [g(k[0], (25 * c, 16), 25 * c), z(16), g(k[1], (64, 32), 64), z(32), g(k[2], (q, 64), q), z(64), g(k[3], (64, 10), 128), z(10)]
        d = side * side * c
        return [g(k[0], (d, 96), d), z(96), g(k[1], (96, 10), 192), z(10)]

    key = (kind, n, X.shape[1:])
    if key not in _fit:
        def train(X, Y, seed):
            k0, k1 = jax.random.split(jax.random.PRNGKey(seed))
            P = init(k0)
            loss = lambda p, x, t: -(jax.nn.log_softmax(net(p, x)) * t).sum(1).mean()

            def step(s, t):
                P, M, V = s
                i = jax.random.randint(jax.random.fold_in(k1, t), (bs,), 0, n)
                G = jax.grad(loss)(P, X[i], Y[i])
                M = [0.9 * m + 0.1 * g for m, g in zip(M, G)]
                V = [0.99 * v + 0.01 * g * g for v, g in zip(V, G)]
                a, b = 1 - 0.9 ** (t + 1.0), 1 - 0.99 ** (t + 1.0)
                lr = 2e-3 * (1 - t / T)
                P = [p - lr * (m / a / (jnp.sqrt(v / b) + 1e-7) + 1e-4 * p).astype(jnp.float32) for p, m, v in zip(P, M, V)]
                return (P, M, V), None

            Z = [jnp.zeros_like(p) for p in P]
            return jax.lax.scan(step, (P, Z, Z), jnp.arange(T, dtype=jnp.float32).astype(jnp.int32))[0][0]
        _fit[key] = (jax.jit(train), jax.jit(lambda p, x: jax.nn.softmax(net(p, x))))
    tr, ev = _fit[key]
    P = tr(X, np.eye(10, dtype=np.float32)[y], seed)
    out = []
    for q in Q:
        r = [np.asarray(ev(P, q[s:s + 500])) for s in range(0, len(q), 500)]
        out.append(np.concatenate(r))
    return out


def job(a):
    did, kind, OFF, N, SAMPLES, OUT = a
    f = f"{OUT}/{did}_{kind}.npz"
    if os.path.exists(f):
        return f, 0, 0
    t0 = time.time()
    X, y = images(did)
    rng = np.random.default_rng([did, OFF])
    p = rng.permutation(len(y))
    te, pool = p[:3000], p[3000:]
    Pn, sizes, kin = plan(N)
    F = N - int(0.8 * N)
    A, Bt, Tr = [], [], []
    for s in range(SAMPLES):
        r = np.random.default_rng([did, OFF, 1, s])
        q = r.choice(pool, N, False)
        pred, yt, tm = np.zeros((6, len(Pn), F, 10), np.float32), np.zeros((6, F, 10), np.float32), np.zeros((6, len(Pn)), np.float32)
        for k in range(6):
            u = r.permutation(N)
            e, t = q[u[:F]], q[u[F:]]
            yt[k] = np.eye(10)[y[e]]
            sd = r.integers(1 << 30, size=len(Pn))
            for j, (n, _, _, ix) in enumerate(Pn):
                b = t[ix]
                o = fit_predict(kind, X[b], y[b], [X[e], X[b][:500]], int(sd[j]))
                pred[k, j] = o[0]
                tm[k, j] = ((o[1] - np.eye(10)[y[b][:500]]) ** 2).mean()
        A.append(pred.reshape(6, len(Pn), -1)), Bt.append(yt.reshape(6, -1)), Tr.append(tm)
    out = dict(name=SETS[did][0], did=did, kind=kind, N=N, nrow=len(y), ncol=X[0].size, cls=1, pred=np.stack(A), yt=np.stack(Bt), tr=np.stack(Tr))
    t1 = time.time()
    r = np.random.default_rng([did, OFF, 2, len(kind)])
    Y = np.eye(10, dtype=np.float32)[y[te]]
    for t in [N, 2 * N, 4 * N, 8 * N, 16 * N]:
        m = 8 if t <= 2 * N else 4
        dis = m * t <= len(pool)
        m = m if dis else max(2, len(pool) // t)
        dis = m * t <= len(pool)
        q = r.permutation(pool)
        R = []
        for k in range(m):
            b = q[k * t:(k + 1) * t] if dis else r.choice(pool, t, False)
            R.append((Y - fit_predict(kind, X[b], y[b], [X[te]], int(r.integers(1 << 30)))[0]).ravel())
        R = np.stack(R).astype(float)
        out[f"G{t}"], out[f"ov{t}"] = R @ R.T / R.shape[1], 0.0 if dis else t / len(pool)
    np.savez_compressed(f, **out)
    return f, t1 - t0, time.time() - t1


if __name__ == "__main__":
    OFF, N, SAMPLES, OUT = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
    os.makedirs(OUT, exist_ok=True)
    for d in SETS:
        images(d)
    t0 = time.time()
    with get_context("spawn").Pool(2) as pool:
        for f, a, b in pool.imap_unordered(job, [(d, k, OFF, N, SAMPLES, OUT) for k in ("cnn", "dense") for d in SETS], chunksize=1):
            print(f"{os.path.basename(f)} {a + b:.0f}s | {time.time() - t0:.0f}s", flush=True)
