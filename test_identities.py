"""Numerical tests of the identities and of the kinship law.  python test_identities.py"""
import os
import sys

import numpy as np
from math import comb

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from twinlib import forecast as F

r = np.random.default_rng(0)

# 1. averages of K models: with disjoint training sets the error is C + V / K, computed from the Gram matrix of the residuals
R = r.normal(size=(8, 400)) + r.normal(size=400)                      # residuals of eight models on 400 held-out rows
G = R @ R.T / 400
m = len(G)
E, C = np.trace(G) / m, (G.sum() - np.trace(G)) / (m * (m - 1))
V = np.mean([((R[i] - R[j]) ** 2).mean() / 2 for i in range(m) for j in range(m) if i != j])
assert abs(E - C - V) < 1e-12
from itertools import combinations
A4 = np.mean([(R[list(c)].mean(0) ** 2).mean() for c in combinations(range(m), 4)])
assert abs(A4 - (C + V / 4)) < 1e-12
print("split and averages of four: passed")

# 2. kinship law on an estimator whose orders are known: the mean of x_i x_j over pairs, x ~ N(mu, 1)
n, mu, B = 40, 0.35, 200000
V1, V2 = 4 * mu ** 2 / n, 1 / comb(n, 2)
u = lambda x: (x.sum(1) ** 2 - (x ** 2).sum(1)) / (x.shape[1] * (x.shape[1] - 1))
for s in (10, 20, 30):
    x = r.normal(mu, 1, (B, 2 * n - s))
    D = ((u(x[:, :n]) - u(x[:, n - s:])) ** 2).mean() / 2
    law = V1 * (1 - s / n) + V2 * (1 - comb(s, 2) / comb(n, 2))
    lo, hi = (1 - s / n) * (V1 + V2), V1 + V2
    assert abs(D / law - 1) < 0.02 and lo <= D <= hi
    print(f"kinship r = {s / n:.2f}: simulated {D:.5f}, law {law:.5f}, bounds [{lo:.5f}, {hi:.5f}]")

# 3. forecasts for noise-free curves of both types
nn = 400 * 2 ** (np.arange(-8, 1) / 2)
T = 500.0 * 2 ** np.arange(6)
law = lambda x, b, p: p + (1 - p) * (x / 400) ** -b
for name, C_, V_ in (("averaging", lambda x: 0.3 * law(x, 0.5, 0.5), lambda x: 0.25 * 400 / x), ("copying", lambda x: 0.3 * law(x, 0.5, 0.5), lambda x: 0.27 * law(x, 0.5, 0.5))):
    S = dict(n=nn, T=T, E=(C_(nn) + V_(nn))[None], V=V_(nn)[None, :8])
    P, tr = F.parts(S), C_(T) + V_(T)
    e = np.abs(np.log((P["C"] + P["V"])[0] / tr)).mean()
    e4 = np.abs(np.log((P["C"] + P["V"] / 4)[0] / (C_(T) + V_(T) / 4))).mean()
    print(f"{name}: P(copying) = {P['copying'][0]:.3f}, mean |log ratio| one model {e:.3f}, average of four {e4:.3f}")
    assert (P["copying"][0] > 0.5) == (name == "copying") and e < 0.10 and e4 < 0.10
print("all checks passed")
