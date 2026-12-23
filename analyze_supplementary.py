"""Data of Tables 1 and 2 and of the Supplementary Tables -> results/supplementary.json.  python analyze_supplementary.py RAWDIR
decisions   correct decisions of all methods and variants
average     error of averages of four models
ablation    variants of Twins on both scores and on the decisions
parts       forecasts of the two parts at eight times the sample size
kinship     estimates of the private part; kinship law and interpolation
noise       private fraction at 4,000 rows in three groups of datasets
situations  four situations on the test and development datasets
labels      four models on 500 rows each and one model on 2,000 rows"""
import glob
import json
import os
import sys

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.optimize import nnls
from scipy.special import gammaln
from scipy.stats import spearmanr, wilcoxon

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from twinlib import forecast as F
from twinlib.data import DEVELOPMENT_1
from twinlib.learners import LEARNERS
from twinlib.load import arrays, load
from twinlib.stats import boot, by_dataset, compare, holm

RAW = sys.argv[1]
D = np.load(f"{HERE}/experiment_data_test.npy", allow_pickle=True).item()
S, P, PA = D["S"], D["P"], D["PA"]
Z = np.load(f"{HERE}/experiment_data_development.npy", allow_pickle=True).item()["S"]
did, kind, tE, t4 = S["did"], S["kind"], S["tE"], S["t4"]
out = {}
f_ = float

# decisions: does the error fall by at least a required amount from 500 to 4,000 rows?
cut, th = 1 - tE[:, 3] / tE[:, 0], np.arange(0.05, 0.501, 0.025)
acc, W = {}, {}
for m in P:
    g = np.zeros(len(cut)) if m == "Last observed error" else 1 - P[m][:, 3] / P[m][:, 0]
    A = np.array([by_dataset(((g > t) == (cut > t)).astype(float), did)[0] for t in th])
    acc[m] = A.mean(0)
    W[m] = dict(acc=A.mean(1).tolist(), mean=f_(A.mean()), ci=boot(A.mean(0)).tolist(), mae=f_(by_dataset(np.abs(g - cut), did)[0].mean()))
comp = [m for m in W if m != "Twins" and not m.startswith("(")]
for m in W:
    if m != "Twins":
        d = acc["Twins"] - acc[m]
        W[m].update(p=f_(wilcoxon(d).pvalue), wins=int((d > 1e-12).sum()), losses=int((d < -1e-12).sum()))
for m, h in zip(comp, holm([W[m]["p"] for m in comp])):
    W[m]["holm"] = f_(h)
maj = np.mean([by_dataset(((cut > t) == ((cut > t).mean() > 0.5)).astype(float), did)[0].mean() for t in th])
out["decisions"] = dict(threshold=th.tolist(), methods=W, majority=f_(maj), n=len(cut), compared=len(comp))

# averages of four models
r = S["A"][:, -1:] / S["E"][:, [4]]
PA = dict(PA, **{m + ", scaled": P[m] * r for m in ("Joint fit, training and held-out", "Boosting on LCDB")})
ok = np.isfinite(t4[:, 1])
sc = {m: F.score(p[ok], t4[ok]) for m, p in PA.items()}
out["average"], _ = compare(sc, did[ok], "Twins", tuple(m for m in PA if m.startswith("(")))

# ablation on both scores
out["ablation"] = {}
for m in P:
    if m.startswith("(") and "boosting" not in m:
        out["ablation"][m] = dict(decisions=W[m]["mean"], decisions_p=W[m]["p"])
        for nm, rel in (("forecast_error", False), ("improvement_error", True)):
            b, x = by_dataset(F.score(P["Twins"], tE, rel), did)[0], by_dataset(F.score(P[m], tE, rel), did)[0]
            i = np.random.default_rng(0).integers(len(x), size=(10000, len(x)))
            q = (x[i].mean(1) / b[i].mean(1) - 1) * 100
            out["ablation"][m][nm] = dict(mean=f_(x.mean()), change=f_((x.mean() / b.mean() - 1) * 100), ci=np.percentile(q, [2.5, 97.5]).tolist(),
                                          p=f_(wilcoxon(x - b).pvalue), wins=int((x > b).sum()), datasets=len(x))

# the two parts at 4,000 rows
M = json.load(open(f"{HERE}/results/mechanism.json"))["parts8"]
k8 = np.array(M["kind"])
Cf, Ct, Vf, Vt = (np.array(M[k]) for k in ("Cf", "Ct", "Vf", "Vt"))
row = lambda i: dict(n=int(i.sum()), C=f_(np.exp(np.median(np.abs(np.log(Cf / Ct)[i])))), V=f_(np.exp(np.median(np.abs(np.log(Vf / Vt)[i])))),
                     biasC=f_(np.exp(np.median(np.log(Cf / Ct)[i]))), biasV=f_(np.exp(np.median(np.log(Vf / Vt)[i]))),
                     C_total=f_(np.median((np.abs(Cf - Ct) / (Ct + Vt))[i])), V_total=f_(np.median((np.abs(Vf - Vt) / (Ct + Vt))[i])))
out["parts"] = dict({q: row(k8 == q) for q in LEARNERS}, all=row(np.ones(len(k8), bool)), rC=M["rC"], rV=M["rV"])

# kinship
K = {}
for g in sorted(glob.glob(f"{RAW}/raw_kin/*.npz")):
    a = np.load(g)
    if int(a["did"]) in DEVELOPMENT_1:
        K[int(a["did"]), str(a["kind"])] = {k: a[k] for k in a.files}
Q = arrays(load(f"{RAW}/raw_development1_500", 500), 500)
kin, n, rows = 0.587, Q["n"], []
for (d, k), a in K.items():
    i = (Q["did"] == d) & (Q["kind"] == k)
    ref, lv, x = np.log(a["E"][7] - a["C"][7]), np.log(np.maximum(Q["V"][i][:, 3:7], 1e-12)), np.log(n[3:7])
    b = ((x - x.mean()) * (lv - lv.mean(1, keepdims=True))).sum(1) / ((x - x.mean()) ** 2).sum()
    e = [np.log(Q["Dbig"][i]) - ref, np.log(Q["Dbig"][i] / (1 - kin)) - ref, np.log(Q["Dbig"][i] / Q["kappa"][i]) - ref, lv.mean(1) + b * (np.log(n[7]) - x.mean()) - ref]
    rows.append([d] + [abs(v.mean()) for v in e] + [np.abs(v).mean() for v in e])
rows = np.array(rows)
tb = [f_(by_dataset(rows[:, j], rows[:, 0])[0].mean()) for j in range(1, 9)]
nm = ("No correction", "Division by 1 - r", "Kinship correction", "Extension of the smaller sizes")
n0, ORD = 400, [1, 2, 3, 4, 6, 9, 13, 20, 40, 100]
lC = lambda a, b: gammaln(a + 1) - gammaln(b + 1) - gammaln(a - b + 1)
rr = next(iter(K.values()))["r"]
B = np.zeros((9, len(ORD)))
for j, k in enumerate(ORD):
    m = np.rint(rr * n0)
    B[m >= k, j] = np.exp(lC(m[m >= k], k) - lC(n0, k))
A, a_, b_, held = np.c_[1 - B, np.ones(9)], [0, 2, 4, 6, 8], [1, 3, 5, 7], {}
for q in LEARNERS:
    ob, la, ip = [], [], []
    for (d, k), a in K.items():
        if k == q:
            v = a["D"].mean(0)
            x, _ = nnls(A[a_], v[a_])
            ob.append(v[b_] / v[0]), la.append(A[b_] @ x / v[0]), ip.append(PchipInterpolator(rr[a_], v[a_])(rr[b_]) / v[0])
    ob, la, ip = map(np.array, (ob, la, ip))
    t = ((ob - ob.mean()) ** 2).sum()
    held[q] = dict(law=f_(1 - ((la - ob) ** 2).sum() / t), interpolation=f_(1 - ((ip - ob) ** 2).sum() / t))
out["kinship"] = dict(five_samples=dict(zip(nm, tb[:4])), one_sample=dict(zip(nm, tb[4:])), held=held)

# private fraction at 4,000 rows by the lowest error of a dataset
best, frac = [], {q: [] for q in LEARNERS}
for X in (S, Z):
    for d in np.unique(X["did"]):
        i = X["did"] == d
        v = {q: np.nanmean((X["tE"][i & (X["kind"] == q), 3] - X["tC"][i & (X["kind"] == q), 3]) / X["tE"][i & (X["kind"] == q), 3])
             if np.isfinite(X["tC"][i & (X["kind"] == q), 3]).any() else np.nan for q in LEARNERS}
        if np.isfinite(list(v.values())).all():
            best.append(np.nanmin(X["tE"][i, 3]))
            for q in LEARNERS:
                frac[q].append(v[q])
best = np.array(best)
g = np.digitize(best, np.quantile(best, [1 / 3, 2 / 3]))
out["noise"] = dict(datasets=[int((g == t).sum()) for t in range(3)], best=[f_(np.median(best[g == t])) for t in range(3)],
                    fraction={q: [f_(np.array(frac[q])[g == t].mean()) for t in range(3)] for q in LEARNERS}, rho={q: f_(spearmanr(best, frac[q])[0]) for q in LEARNERS})

# four situations measured inside the sample
def situations(X):
    fr, p, c = X["V"][:, 6] / X["E"][:, 6], F.parts(X)["copying"], X["C"]
    fall, gain, eq = 1 - c[:, 6] / c[:, 2], 1 - X["tE"][:, 3] / X["tE"][:, 0], X["t4"][:, 0] / X["tE"][:, 2]
    r = []
    for s, i in (("differ, fading", (fr >= 0.3) & (p < 0.5)), ("differ, constant fraction", (fr >= 0.3) & (p >= 0.5)), ("agree, shared part falls", (fr < 0.3) & (fall >= 0.1)), ("agree, shared part constant", (fr < 0.3) & (fall < 0.1))):
        i = i & np.isfinite(gain) & np.isfinite(eq)
        r.append(dict(situation=s, n=int(i.sum()), datasets=int(len(np.unique(X["did"][i]))), rows=f_(gain[i].mean()), ratio=f_(np.median(eq[i])), better=f_((eq[i] < 1).mean()),
                      learners={q: int((X["kind"][i] == q).sum()) for q in LEARNERS}))
    return r


def labels(X):
    r = {}
    for q in LEARNERS:
        i = (X["kind"] == q) & np.isfinite(X["t4"][:, 0]) & np.isfinite(X["tE"][:, 2])
        v = by_dataset(np.log(X["t4"][i, 0] / X["tE"][i, 2]), X["did"][i])[0]
        r[q] = dict(ratio=f_(np.exp(np.median(v))), better=int((v < 0).sum()), datasets=len(v), p=f_(wilcoxon(v).pvalue))
    return r


out["situations"], out["labels"] = dict(test=situations(S), development=situations(Z)), dict(test=labels(S), development=labels(Z))
fr = S["V"][:, 6] / S["E"][:, 6]
out["rho_fraction_average"] = f_(spearmanr(fr, 1 - t4[:, 0] / tE[:, 0])[0])
true = t4[:, 0] < tE[:, 2]
base = by_dataset(((D["PA"]["Twins"][:, 0] < P["Twins"][:, 2]) == true).astype(float), did)[0]
out["choice"] = {"Twins": dict(mean=f_(base.mean())), "Always the single model": dict(mean=f_(by_dataset((~true).astype(float), did)[0].mean()), p=f_(wilcoxon(base - by_dataset((~true).astype(float), did)[0]).pvalue))}
for m in PA:
    if m != "Twins":
        x = by_dataset(((PA[m][:, 0] < P[m.replace(", scaled", "")][:, 2]) == true).astype(float), did)[0]
        out["choice"][m] = dict(mean=f_(x.mean()), p=f_(wilcoxon(base - x).pvalue))
# exponent of the private part between 500 and 4,000 rows
v = S["tE"] - S["tC"]
with np.errstate(invalid="ignore", divide="ignore"):
    e = -np.log(v[:, 3] / v[:, 0]) / np.log(8)
out["exponent"] = {q: dict(median=f_(np.nanmedian(e[(kind == q) & np.isfinite(e)])), n=int(((kind == q) & np.isfinite(e)).sum())) for q in LEARNERS}
json.dump(out, open(f"{HERE}/results/supplementary.json", "w"), indent=1)
