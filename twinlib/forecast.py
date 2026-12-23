"""Twins: forecast the error of a learner at larger training sizes from the shared and the private part of the error in a sample.

averaging learner   V(n) = v / n          the private part vanishes with more rows, and C = E - V follows the law of the shared part
copying learner     V(n) = rho C(n)       the private part is a constant fraction of the error, and E, C and V follow the law of the shared part

law of the shared part   k [phi + (1 - phi) (n / M)^-beta]        floor and decreasing term; M is the largest training size in the sample
forecast                 E_K(n) = C(n) + V(n) / K                 one model (K = 1) or the average of K models trained on disjoint rows

The scale k has a closed form, (phi, beta) are integrated over a grid, and the two types are weighted by their posterior probabilities.
The hyperparameters come from tune_hyperparameters.py (Supplementary Table 21)."""
import numpy as np

TWINS = dict(gv=0.54, bv=0.000112, p1=0.00223, mb=0.168, sb=0.812, pa=0.786, pb=0.155, gc=0.645, bc=1.83e-05)
TOTAL = dict(mb=5.98, sb=0.972, pa=1.16, pb=1.51, gc=0.235, bc=4.64e-07)
_b = np.exp(np.linspace(np.log(0.03), np.log(2.0), 24))
_p = np.r_[0, np.linspace(0.04, 0.98, 15)]
BETA, PHI = [a.ravel()[:, None] for a in np.meshgrid(_b, _p, indexing="ij")]


def _normal(ll):
    p = np.exp(ll - ll.max(1, keepdims=True))
    return p / p.sum(1, keepdims=True)


def shared_law(Y, E, s, q, h):
    """Posterior mean and s.d. of the log of the law at the relative sizes q, and the posterior mean of its floor k phi.
    Residuals are measured relative to the total error E; a size that is j steps below the largest one gets weight gc^j."""
    w = h["gc"] ** np.arange(len(s) - 1, -1, -1)
    g, G = PHI + (1 - PHI) * s ** -BETA, np.log(PHI + (1 - PHI) * q ** -BETA)
    y, u = Y / E, 1 / E
    a, b = (y * u * w) @ g.T, (u ** 2 * w) @ (g.T ** 2)
    k = np.maximum(a / b, 1e-9)
    rss = np.maximum((y ** 2 * w).sum(1)[:, None] - a ** 2 / b, 0)
    lp = (-0.5 * (np.log(BETA / h["mb"]) / h["sb"]) ** 2 + (h["pa"] - 1) * np.log(PHI + 0.01) + (h["pb"] - 1) * np.log(1.01 - PHI))[:, 0]
    p = _normal(-(1 + (w.sum() - 1) / 2) * np.log(h["bc"] + rss / 2) + lp)
    lk = np.log(k)
    m = (p * lk).sum(1)[:, None] + p @ G
    m2 = (p * lk ** 2).sum(1)[:, None] + 2 * (p * lk) @ G + p @ G ** 2
    return m, np.sqrt(np.maximum(m2 - m ** 2, 0)), (p * k) @ PHI[:, 0]


def parts(S, h=None, learner_type=None, nv=8):
    """S: dict with training sizes n, errors E [cases, 9], private parts V [cases, 8] and targets T.
    learner_type: 0 (averaging) or 1 (copying) uses one type alone. nv: number of sizes at which V is used.
    Returns dict: C, V at the targets, sd = posterior s.d. of log(C + V), copying = probability of the copying type, floor = floor of C."""
    h = h or TWINS
    s, q, a = S["n"] / S["n"][-1], S["T"] / S["n"][-1], nv
    E, V, r, j = S["E"], S["V"][:, :a], np.r_[s, q], len(s)
    lV, w = np.log(np.maximum(V, 1e-12)), h["gv"] ** np.arange(a - 1, -1, -1)
    mean = lambda x: (x * w).sum(1) / w.sum()
    # copying type: the total error follows the law, V is a constant fraction
    l1, s1, f1 = shared_law(E, E, s, r, h)
    share = np.exp(mean(lV - l1[:, :a])).clip(0, 0.98)[:, None]      # V / E = rho / (1 + rho)
    # averaging type: V = v / n, the remaining error follows the law
    V0 = np.exp(mean(lV + np.log(s[:a])))[:, None] / r
    l0, s0, f0 = shared_law(np.maximum(E - np.c_[V, V0[:, a:j]], 0.01 * E), E, s, r, h)
    # posterior probability of the copying type from log V
    g = np.stack([-np.broadcast_to(np.log(s[:a]), V.shape), l1[:, :a]], 1)
    d = lV[:, None] - g
    k = (d * w).sum(2) / w.sum()
    rss = ((d - k[:, :, None]) ** 2 * w).sum(2)
    p = _normal(-(1 + (w.sum() - 1) / 2) * np.log(h["bv"] + rss / 2) + np.log([1 - h["p1"], h["p1"]]))[:, 1]
    if learner_type is not None:
        p = np.full(len(p), float(learner_type))
    P = p[:, None]
    E1 = np.exp(l1[:, j:])
    C1, V1, C0, Vq = E1 * (1 - share), E1 * share, np.exp(l0[:, j:]), V0[:, j:]
    C, V_ = P * C1 + (1 - P) * C0, P * V1 + (1 - P) * Vq
    # s.d. of the log forecast: within each type and between the two types
    w0 = C0 / (C0 + Vq) * s0[:, j:]
    sd = np.sqrt(P * s1[:, j:] ** 2 + (1 - P) * w0 ** 2 + P * (1 - P) * np.log(E1 / (C0 + Vq)) ** 2)
    return dict(C=C, V=V_, sd=sd, copying=p, floor=p * (1 - share[:, 0]) * f1 + (1 - p) * f0)


def twins(S, K=1, **kw):
    R = parts(S, **kw)
    return R["C"] + R["V"] / K


def total_error_law(S, h=None):
    """Total-error law: the law of the shared part, applied to the total error."""
    s, q = S["n"] / S["n"][-1], S["T"] / S["n"][-1]
    return np.exp(shared_law(S["E"], S["E"], s, q, h or TOTAL)[0])


def score(P, test_error, rel=False):
    """Mean |log(forecast / test_error)| over the targets beyond the sample size. rel: forecasts and test errors are first divided by their values at the sample size."""
    d = np.log(P / test_error)
    if rel:
        d = d - d[:, :1]
    return np.nanmean(np.abs(d[:, 1:]), 1)
