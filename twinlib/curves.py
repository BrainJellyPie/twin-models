"""Competing methods that fit curves to the errors inside a sample (Supplementary Note 4).
The nonlinear fits use a Levenberg-Marquardt solver in JAX, batched over samples and starting points."""
import numpy as np
import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)
_a = jnp.abs
_e = lambda z: jnp.exp(-jnp.clip(z, 0, 50))
# s = training size / largest training size in the sample; names and shapes follow the learning-curve database LCDB
FAMILIES = {
    "pow2": (lambda s, p: p[0] * s ** -_a(p[1]), 2),
    "log2": (lambda s, p: p[0] - p[1] * jnp.log(s), 2),
    "exp2": (lambda s, p: p[0] * jnp.exp(-_a(p[1]) * (s - 1)), 2),
    "ilog2": (lambda s, p: p[0] + p[1] / jnp.log(s * 400 + 1) * 6, 2),
    "pow3": (lambda s, p: p[0] + p[1] * s ** -_a(p[2]), 3),
    "exp3": (lambda s, p: p[0] + p[1] * jnp.exp(-_a(p[2]) * s * 3), 3),
    "vap3": (lambda s, p: jnp.exp(jnp.clip(p[0] + 0.1 * p[1] / s + p[2] * jnp.log(s), -30, 30)), 3),
    "expp3": (lambda s, p: p[0] + _e(_a(p[1]) * (s * 10) ** jnp.clip(p[2], 0, 3)), 3),
    "logpow3": (lambda s, p: p[0] / (1 + (s * 10 / jnp.exp(jnp.clip(p[1], -20, 20))) ** jnp.clip(p[2], -5, 5)), 3),
    "mmf4": (lambda s, p: (p[0] * _a(p[1]) + p[2] * (s * 10) ** _a(p[3])) / (_a(p[1]) + (s * 10) ** _a(p[3]) + 1e-12), 4),
    "wbl4": (lambda s, p: p[0] - p[1] * _e(_a(p[2]) * (s * 10) ** jnp.clip(p[3], 0, 3)), 4),
    "exp4": (lambda s, p: p[0] + jnp.exp(jnp.clip(p[3] - _a(p[1]) * (s * 10) ** jnp.clip(p[2], 0, 3), -50, 3)), 4),
    "pow4": (lambda s, p: p[0] + p[1] * (s * 10 + _a(p[3])) ** -_a(p[2]), 4),
}


def _lm(f, k, s, y, w, p0, iters=80):
    """One damped least-squares run; vmapped over restarts and cases."""
    res = lambda p: jnp.nan_to_num((f(s, p) - y) * w, nan=1e3, posinf=1e3, neginf=-1e3)
    J = jax.jacfwd(res)

    def step(c, _):
        p, lam, cost = c
        r, A = res(p), jnp.nan_to_num(J(p))
        H = A.T @ A
        d = jnp.linalg.solve(H + lam * (jnp.diag(jnp.diag(H)) + 1e-9 * jnp.eye(k)), A.T @ r)
        q = p - jnp.nan_to_num(d)
        cn = (res(q) ** 2).sum()
        ok = cn < cost
        return (jnp.where(ok, q, p), jnp.where(ok, lam * 0.3, lam * 4).clip(1e-10, 1e8), jnp.where(ok, cn, cost)), None

    (p, _, c), _ = jax.lax.scan(step, (p0, 1e-2, (res(p0) ** 2).sum()), None, iters)
    return p, c


def fit_families(s, E, S, restarts=16, seed=0):
    """s: [a] relative sizes, E: [cases, a] errors, S: [t] relative target sizes -> {family: [cases, t]}, {family: [cases] cost}."""
    rng = np.random.default_rng(seed)
    out, cost = {}, {}
    sc = E[:, -1:]
    Y, W = jnp.asarray(E / sc), jnp.asarray(sc / E)
    for name, (f, k) in FAMILIES.items():
        P0 = rng.normal(size=(restarts, k))
        P0[0] = 0.5
        P0[:, 0] = np.r_[1, rng.uniform(0.2, 1.1, restarts - 1)]
        run = jax.jit(jax.vmap(lambda y, w: jax.vmap(lambda p: _lm(f, k, jnp.asarray(s), y, w, p))(jnp.asarray(P0))))
        p, c = run(Y, W)
        b = np.argmin(np.asarray(c), 1)
        p = np.asarray(p)[np.arange(len(E)), b]
        out[name] = np.asarray(jax.vmap(lambda q: f(jnp.asarray(S), q))(jnp.asarray(p))) * sc
        cost[name] = np.asarray(c)[np.arange(len(E)), b]
    return out, cost


def clip(P, E):
    """Forecasts are limited to the range from 1% of the last observed error to the largest observed error."""
    P = np.where(np.isfinite(P), P, E[:, -1:])
    return np.clip(P, 0.01 * E[:, -1:], np.maximum(E.max(1, keepdims=True), E[:, -1:]))


def nnls_law(s, y, w, S, betas=np.linspace(0.05, 2, 40)):
    """min over c, b >= 0 and beta of sum w^2 (y - c - b s^-beta)^2, closed form for (c, b); y: [cases, a]."""
    best = np.full(len(y), np.inf)
    out, par = np.zeros((len(y), len(S))), np.zeros((len(y), 3))
    for be in betas:
        x, W = s ** -be, w ** 2
        Sw, Sx, Sxx, Sy, Sxy = W.sum(1), (W * x).sum(1), (W * x * x).sum(1), (W * y).sum(1), (W * x * y).sum(1)
        b = (Sw * Sxy - Sx * Sy) / (Sw * Sxx - Sx ** 2)
        c = (Sy - b * Sx) / Sw
        b = np.where(c < 0, Sxy / Sxx, b)
        c = np.where(c < 0, 0, c)
        c, b = np.where(b < 0, Sy / Sw, c), np.maximum(b, 0)
        r = (W * (y - c[:, None] - b[:, None] * x) ** 2).sum(1)
        k = r < best
        best[k] = r[k]
        out[k] = (c[:, None] + b[:, None] * S ** -be)[k]
        par[k] = np.c_[c, b, np.full(len(y), be)][k]
    return out, par


def inverse_root(s, E, S, q=0.5):
    """Error = floor + b n^-q with the exponent fixed by theory."""
    A = np.c_[np.ones_like(s), s ** -q]
    out = []
    for e in E:
        w = 1 / e
        c = np.linalg.lstsq(A * w[:, None], e * w, rcond=None)[0]
        out.append(c[0] + c[1] * S ** -q)
    return np.array(out)


def last_slope(s, E, S, k=3):
    """Local power law through the last k sizes."""
    x, y = np.log(s[-k:]), np.log(E[:, -k:])
    b = ((x - x.mean()) * (y - y.mean(1, keepdims=True))).sum(1) / ((x - x.mean()) ** 2).sum()
    return np.exp(y.mean(1, keepdims=True) + b[:, None] * (np.log(S) - x.mean()))


def piecewise_power(s, E, S):
    """Jain et al. (CVPR 2023): quadratic in log-log coordinates up to a switch point, straight afterwards."""
    x, y, X = np.log(s), np.log(E), np.log(S)
    out = []
    for v in y:
        c = np.polyfit(x, v, 2)
        d = lambda t: 2 * c[0] * t + c[1]
        sl = min(d(0.0), 0.0)
        out.append(np.exp(np.polyval(c, 0.0) + sl * X))
    return np.array(out)


def gp(s, E, S):
    """Gaussian process on log error against log size with a linear mean; length scale, amplitude and noise by marginal likelihood."""
    x, X, Y = np.log(s), np.log(S), np.log(E)
    m = Y.mean(1, keepdims=True)
    best, out = np.full(len(Y), -np.inf), np.zeros((len(Y), len(S)))
    for ell in (0.7, 1.5, 3.0):
        for amp in (0.02, 0.05, 0.1, 0.2):
            for nz in (0.01, 0.02, 0.04, 0.08, 0.16):
                k = lambda a, b: 1.0 + 0.5 * np.outer(a, b) + amp ** 2 * np.exp(-0.5 * (a[:, None] - b[None]) ** 2 / ell ** 2)
                K = k(x, x) + nz ** 2 * np.eye(len(x))
                a = np.linalg.solve(K, (Y - m).T).T
                ll = -0.5 * ((Y - m) * a).sum(1) - 0.5 * np.linalg.slogdet(K)[1]
                q = ll > best
                best[q] = ll[q]
                out[q] = np.exp(m + a @ k(x, X))[q]
    return out


def cortes(s, E, Tr, S):
    """Cortes et al. (NeurIPS 1993): test error = a + b n^-alpha and training error = a - c n^-alpha share one asymptote."""
    A = []
    for e, t in zip(E, Tr):
        d = np.maximum(e - t, 1e-6)
        al = -np.polyfit(np.log(s), np.log(d), 1)[0]
        al = np.clip(al, 0.05, 2)
        B = np.c_[np.r_[np.ones_like(s), np.ones_like(s)], np.r_[s ** -al, 0 * s], np.r_[0 * s, -s ** -al]]
        c = np.linalg.lstsq(B, np.r_[e, t], rcond=None)[0]
        A.append(c[0] + c[1] * S ** -al)
    return np.array(A)


# ------------------------------------------------------------------------------------------------ Bayesian curve prior of LC-PFN
# LC-PFN (Adriaensen et al., NeurIPS 2023) is a transformer trained to imitate Bayesian inference under a published prior over curves:
# a weighted sum of three families plus Gaussian noise. Here the same posterior is computed directly by ensemble MCMC.
_LO = np.array([0, 0, 0, 0.0, -0.6, 0, -0.5, 0, 0], float)         # uniform: three weights, pow3 (c, a), ilog2 (c, a), janoschek (a, beta)
_HI = np.array([1, 1, 1, 1.25, 0.6, 1, 0.5, 1, 2], float)
_MU, _SG = np.array([0, -2, 0, -4.0]), np.array([2, 1, 0.5, 1.0])  # normal on the log: pow3 alpha, janoschek k and delta, noise s.d.


def _curve(p, x):
    return (p[0] * (p[3] - p[4] * x ** -jnp.exp(p[9])) + p[1] * (p[5] - p[6] / jnp.log(x + 1))
            + p[2] * (p[7] - (p[7] - p[8]) * jnp.exp(-jnp.exp(p[10]) * x ** jnp.exp(p[11]))))


def lcpfn_posterior(n, E, T, walkers=64, steps=6000, keep=3000, seed=0, m=300000):
    """Posterior median of the noiseless curve at the targets. Scores are 1 - error / (1.05 x largest error); the smallest size sits at x = 1."""
    rng = np.random.default_rng(seed)
    x, X = np.asarray(n, float) / n[0], np.asarray(T, float) / n[0]
    grid = np.unique(np.r_[x, X])
    top = 1.05 * E.max(1)
    Z = 1 - E / top[:, None]
    # starting points: the prior curves that agree best with each case
    P = np.c_[rng.uniform(_LO, _HI, (m * 8, 9)), rng.normal(_MU, _SG, (m * 8, 4))]
    with np.errstate(all="ignore"):
        Y = np.asarray(jax.jit(jax.vmap(lambda p: _curve(p, jnp.asarray(grid))))(jnp.asarray(P)))
    ok = np.isfinite(Y).all(1) & (Y[:, -1] > Y[:, 0]) & (Y.min(1) >= 0) & (Y.max(1) <= 1)
    P, Y = P[ok][:m], Y[ok][:m]
    F = Y[:, np.searchsorted(grid, x)]
    S0 = np.zeros((len(E), walkers, 13))
    for i, z in enumerate(Z):
        r2 = ((F - z) ** 2).sum(1)
        k = np.argpartition(r2, walkers)[:walkers]
        S0[i] = P[k]
        S0[i, :, 12] = np.clip(0.5 * np.log(r2[k] / len(x) + 1e-6), -7, -1)
    gx, xx = jnp.asarray(grid), jnp.asarray(x)

    def logp(p, z):
        y = _curve(p, gx)
        good = jnp.all(jnp.isfinite(y)) & (y[-1] > y[0]) & (y.min() >= 0) & (y.max() <= 1) & jnp.all(p[:9] >= _LO) & jnp.all(p[:9] <= _HI)
        lp = -0.5 * (((p[9:] - _MU) / _SG) ** 2).sum()
        ll = -0.5 * ((_curve(p, xx) - z) ** 2).sum() * jnp.exp(-2 * p[12]) - len(x) * p[12]
        return jnp.where(good, jnp.nan_to_num(lp + ll, nan=-1e30), -1e30)

    lp2 = jax.vmap(logp, (0, None))
    h = walkers // 2

    def chain(s0, z, key):
        def half(s, l, o, k):                                       # stretch move of one half of the walkers against the other half
            a, b, c = jax.random.split(k, 3)
            zz = (1 + jax.random.uniform(a, (h,))) ** 2 / 2
            q = o[jax.random.randint(b, (h,), 0, h)]
            t = q + zz[:, None] * (s - q)
            lt = lp2(t, z)
            acc = jnp.log(jax.random.uniform(c, (h,))) < 12 * jnp.log(zz) + lt - l
            return jnp.where(acc[:, None], t, s), jnp.where(acc, lt, l), acc.mean()

        def step(c, k):
            s, l = c
            k1, k2 = jax.random.split(k)
            u, lu, a1 = half(s[:h], l[:h], s[h:], k1)
            v, lv, a2 = half(s[h:], l[h:], u, k2)
            s, l = jnp.concatenate([u, v]), jnp.concatenate([lu, lv])
            return (s, l), (s[::8], (a1 + a2) / 2)
        (_, _), (tr, acc) = jax.lax.scan(step, (s0, lp2(s0, z)), jax.random.split(key, steps))
        q = tr[-keep:][::10].reshape(-1, 13)
        Yt = jax.vmap(lambda p: _curve(p, jnp.asarray(X)))(q)
        return jnp.median(Yt, 0), jnp.median(jax.vmap(lambda p: _curve(p, jnp.asarray(X)))(tr[-keep // 2:][::10].reshape(-1, 13)), 0), acc[-keep:].mean()

    run = jax.jit(jax.vmap(chain))
    M, M2, A = [], [], []
    for i in range(0, len(E), 64):
        j = np.r_[i:min(i + 64, len(E))]
        pad = np.r_[j, np.repeat(j[-1], 64 - len(j))]
        a, b, c = run(jnp.asarray(S0[pad]), jnp.asarray(Z[pad]), jax.random.split(jax.random.PRNGKey(seed + i), 64))
        M.append(np.asarray(a)[:len(j)]), M2.append(np.asarray(b)[:len(j)]), A.append(np.asarray(c)[:len(j)])
    M, M2 = np.concatenate(M), np.concatenate(M2)
    return (1 - M) * top[:, None], dict(acceptance=float(np.concatenate(A).mean()), half_chain_gap=float(np.median(np.abs(np.log(np.maximum(1 - M, 1e-4) / np.maximum(1 - M2, 1e-4))))))
