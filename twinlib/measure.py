"""Training plan inside a sample, held-out predictions and test errors.

A sample of N rows is split at random into held-out rows (20%) and M = 0.8 N training rows. Models of one split:
  sizes M/16 ... M/4    four models on disjoint rows
  sizes M/2.8, M/2      two models on disjoint rows
  size  M/1.41          two models that together cover all training rows and share a fraction r of their rows
  size  M               one model
From size M/5.6 to M/2, one additional model shares the fraction r of its rows with the first model.
"""
import numpy as np

from .learners import predict


def plan(N):
    """List of (size, slot, role, row positions inside the pool)."""
    M = int(0.8 * N)
    s = [int(round(M / 2 ** (k / 2))) for k in range(8, -1, -1)]        # nine sizes, a factor sqrt(2) apart
    big = s[7]
    kin = (2 * big - M) / big
    out = []
    for i, n in enumerate(s[:7]):
        for k in range(min(4, M // n)):
            out.append((n, k, "twin", np.arange(k * n, (k + 1) * n)))
        if i >= 3:
            sh = int(round(kin * n))
            out.append((n, 9, "sib", np.r_[0:sh, M - (n - sh):M]))
    out.append((big, 0, "big", np.arange(big)))
    out.append((big, 1, "big", np.arange(M - big, M)))
    out.append((M, 0, "full", np.arange(M)))
    return out, s, kin


def measure_sample(kind, X, y, rng, reps=6):
    """X, y: the N sample rows. The same generator is used for every learner, which gives all learners the same splits."""
    N = len(y)
    P, sizes, kin = plan(N)
    F = N - int(0.8 * N)
    pred, yt, tr_mse = np.zeros((reps, len(P), F), np.float32), np.zeros((reps, F), np.float32), np.zeros((reps, len(P)), np.float32)
    for r in range(reps):
        p = rng.permutation(N)
        te, tr = p[:F], p[F:]
        yt[r] = y[te]
        seeds = rng.integers(1 << 30, size=len(P))
        for j, (n, k, role, ix) in enumerate(P):
            q = tr[ix]
            a, b = predict(kind, X[q], y[q], [X[te], X[q]], int(seeds[j]))
            pred[r, j] = a
            tr_mse[r, j] = ((b - y[q]) ** 2).mean()
    return pred, yt, tr_mse


def test_errors(kind, X, y, Xt, yt, sizes, rng, models):
    """Gram matrices of the test residuals of models trained on the remaining rows: diagonal = error, off-diagonal = shared part.
    Returns {size: (gram, overlap fraction)}."""
    out = {}
    for t in sizes:
        m = models(t)
        disjoint = m * t <= len(y)
        p = rng.permutation(len(y))
        R = []
        for k in range(m):
            q = p[k * t:(k + 1) * t] if disjoint else rng.choice(len(y), t, False)
            R.append(yt - predict(kind, X[q], y[q], [Xt], int(rng.integers(1 << 30)))[0])
        R = np.stack(R).astype(float)
        out[t] = (R @ R.T / len(yt), 0.0 if disjoint else t / len(y))
    return out
