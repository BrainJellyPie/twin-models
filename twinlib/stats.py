"""Paired comparisons with the dataset as the unit."""
import numpy as np
from scipy.stats import rankdata, wilcoxon


def by_dataset(x, did):
    ids = np.unique(did)
    return np.array([np.nanmean(x[did == d]) for d in ids]), ids


def holm(p):
    p = np.asarray(p, float)
    o, out, run = np.argsort(p), np.empty(len(p)), 0.0
    for k, i in enumerate(o):
        run = max(run, min(1.0, p[i] * (len(p) - k)))
        out[i] = run
    return out


def boot(x, B=10000, seed=0):
    r = np.random.default_rng(seed)
    m = x[r.integers(len(x), size=(B, len(x)))].mean(1)
    return np.percentile(m, [2.5, 97.5])


def compare(scores, did, ours, ablation=()):
    """scores: {method: per-case score, lower is better}."""
    T = {m: by_dataset(s, did)[0] for m, s in scores.items()}
    ref, comp = T[ours], [m for m in T if m != ours and m not in ablation]
    M = np.stack([T[m] for m in [ours] + comp], 1)
    rk = rankdata(M.round(12), axis=1)                             # equal scores share their mean rank
    p = [wilcoxon(ref - T[m]).pvalue for m in comp]
    q = dict(zip(comp, holm(p)))
    out = {ours: dict(mean=ref.mean(), ci=boot(ref).tolist(), rank=rk[:, 0].mean(), datasets=len(ref))}
    for i, m in enumerate(comp):
        d = T[m] - ref
        out[m] = dict(mean=T[m].mean(), ci=boot(T[m]).tolist(), rank=rk[:, i + 1].mean(), wins=int((d > 0).sum()), losses=int((d < 0).sum()), p=p[i], holm=q[m], diff_ci=boot(d).tolist())
    for m in ablation:
        d = T[m] - ref
        out[m] = dict(mean=T[m].mean(), ci=boot(T[m]).tolist(), wins=int((d > 0).sum()), losses=int((d < 0).sum()), p=wilcoxon(d).pvalue, diff_ci=boot(d).tolist(), ablation=True)
    return out, T
