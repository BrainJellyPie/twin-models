"""Data of Figures 4 to 7, computed from the stored forecasts and predictions.
python analyze_forecasts.py RAWDIR [gallery mechanism decisions scope]"""
import json
import os
import sys

import numpy as np
from scipy.stats import spearmanr, wilcoxon

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from twinlib import curves as Cv, forecast as F
from twinlib.learners import LEARNERS
from twinlib.load import arrays, load
from twinlib.stats import boot, by_dataset, holm

RAW = sys.argv[1]
what = sys.argv[2:] or ["gallery", "mechanism", "decisions", "scope"]
dump = lambda name, d: json.dump(d, open(f"{HERE}/results/{name}.json", "w"), indent=1)


def sub(S, i):
    m = len(S["E"])
    return {k: (v[i] if isinstance(v, np.ndarray) and v.ndim and len(v) == m else v) for k, v in S.items()}


def at(S, T):
    return dict(S, T=np.asarray(T, float))


D = np.load(f"{HERE}/experiment_data_test.npy", allow_pickle=True).item()
S, P = D["S"], D["P"]
sc = {m: F.score(p, S["tE"]) for m, p in P.items()}
strongest_competitor = min((m for m in P if m != "Twins" and not m.startswith("(")), key=lambda m: by_dataset(sc[m], S["did"])[0].mean())
print("competing method with the lowest forecast error:", strongest_competitor)

if "gallery" in what:
    fine = np.exp(np.linspace(np.log(25), np.log(16000), 160))
    full = np.isfinite(S["tE"]).all(1)
    out = dict(fine=fine.tolist(), T=S["T"].tolist(), n=S["n"].tolist(), cases=[], strongest_competitor=strongest_competitor)
    for q in ("ridge", "krr", "rf", "gbdt", "knn", "mlp", "tree"):
        i = np.flatnonzero(full & (S["kind"] == q))
        j = i[np.argsort(sc["Twins"][i])[len(i) // 2]]              # the sample with the median forecast error of this learner
        X = at(sub(S, np.array([j])), fine)
        R_ = F.parts(X)
        c, v = R_["C"], R_["V"]
        out["cases"].append(dict(kind=q, dataset=str(S["name"][j]), score=float(sc["Twins"][j]), candidates=len(i), C=c[0].tolist(), V=v[0].tolist(),
                                 floor=float(min(R_["floor"][0], c[0].min())), total_error_law=F.total_error_law(X)[0].tolist(),
                                 power=Cv.clip(Cv.nnls_law(X["n"] / 400, X["E"], 1 / X["E"], fine / 400)[0], X["E"])[0].tolist(),
                                 E=S["E"][j].tolist(), test_error=S["tE"][j].tolist()))
    # forecasts and test errors
    f, t = P["Twins"][:, 1:], S["tE"][:, 1:]
    ok = np.isfinite(t)
    out["scatter"] = dict(f=f[ok].round(5).tolist(), t=t[ok].round(5).tolist(), dist=np.repeat([[2, 4, 8, 16, 32]], len(t), 0)[ok].tolist(),
                          within=float((np.abs(np.log(f[ok] / t[ok])) < np.log(1.25)).mean()), rho=float(spearmanr(f[ok], t[ok])[0]))
    dump("gallery", out)
    print("gallery", [(c["kind"], c["dataset"], round(c["score"], 3)) for c in out["cases"]], out["scatter"]["within"], out["scatter"]["rho"])

if "mechanism" in what:
    out = {}
    base = by_dataset(sc["Twins"], S["did"])[0]
    out["ablation"] = {}
    for m in P:
        if m.startswith("(") and "boosting" not in m:
            x = by_dataset(sc[m], S["did"])[0]
            r = (x / base - 1) * 100
            out["ablation"][m] = dict(change=float((x.mean() / base.mean() - 1) * 100), ci=[float(v) for v in np.percentile(
                [(x[b].mean() / base[b].mean() - 1) * 100 for b in np.random.default_rng(0).integers(len(x), size=(10000, len(x)))], [2.5, 97.5])],
                p=float(wilcoxon(x - base).pvalue), wins=int((x > base).sum()), datasets=len(x))
    R_ = F.parts(S)
    c, v, pc = R_["C"], R_["V"], R_["copying"]
    out["copying"] = {q: pc[S["kind"] == q].round(4).tolist() for q in LEARNERS}
    tV = S["tE"] - S["tC"]
    out["learner"] = {}
    for q in LEARNERS:
        i = S["kind"] == q
        a, b, w = (by_dataset(sc[m][i], S["did"][i])[0] for m in ("Twins", "(total-error law)", strongest_competitor))
        out["learner"][q] = dict(twins=float(a.mean()), total_error_law=float(b.mean()), strongest_competitor=float(w.mean()), p=float(wilcoxon(a - b).pvalue), wins=int((a < b).sum()), datasets=len(a),
                                 share=float((S["V"][i, 6] / S["E"][i, 6]).mean()))
    # each part forecast at 8 times the sample size
    j = 3
    ok = np.isfinite(S["tC"][:, j]) & (S["tC"][:, j] > 0) & (tV[:, j] > 0)
    u = np.array([f"{a}|{b}" for a, b in zip(S["did"], S["kind"])])
    gm = lambda x: np.array([np.exp(np.mean(np.log(x[ok & (u == k)]))) for k in np.unique(u[ok])])
    out["parts8"] = dict(Cf=gm(c[:, j]).tolist(), Ct=gm(S["tC"][:, j]).tolist(), Vf=gm(v[:, j]).tolist(), Vt=gm(tV[:, j]).tolist(),
                         kind=[k.split("|")[1] for k in np.unique(u[ok])])
    for k in ("C", "V"):
        a, b = np.array(out["parts8"][k + "f"]), np.array(out["parts8"][k + "t"])
        out["parts8"]["r" + k] = float(np.corrcoef(np.log(a), np.log(b))[0, 1])
    # forecast intervals with quantiles from the development datasets
    Z = np.load(f"{HERE}/experiment_data_development.npy", allow_pickle=True).item()
    X = Z["S"]
    tau = 0.10
    def z_of(S_, P_):
        sd = np.sqrt(F.parts(S_)["sd"] ** 2 + tau ** 2)
        return np.abs(np.log(P_ / S_["tE"])) / sd, sd
    zd, _ = z_of(X, Z["P"]["Twins"])
    zf, sdf = z_of(S, P["Twins"])
    lev = np.arange(0.05, 1.0, 0.05)
    ok_d, ok_f = np.isfinite(zd[:, 1:]), np.isfinite(zf[:, 1:])
    q_ = np.quantile(zd[:, 1:][ok_d], lev)
    cov = [[float(np.nanmean(np.where(ok_f, zf[:, 1:] <= q, np.nan)[:, k])) for q in q_] for k in range(5)]
    tot = [float((zf[:, 1:][ok_f] <= q).mean()) for q in q_]
    bt = []
    ids = np.unique(S["did"])
    hit = np.array([[(zf[S["did"] == d][:, 1:][ok_f[S["did"] == d]] <= q).mean() for q in q_] for d in ids])
    bs = hit[np.random.default_rng(1).integers(len(ids), size=(5000, len(ids)))].mean(1)
    out["coverage"] = dict(nominal=lev.tolist(), total=tot, by_distance=cov, dataset_mean=hit.mean(0).tolist(), lo=np.percentile(bs, 2.5, 0).tolist(), hi=np.percentile(bs, 97.5, 0).tolist(),
                           width90=float(np.nanmedian(np.exp(np.quantile(zd[:, 1:][ok_d], 0.9) * sdf[:, 1:]))))
    dump("mechanism", out)
    print({k: (round(v["change"], 1), round(v["p"], 5), v["wins"]) for k, v in out["ablation"].items()})
    print({k: (round(v["twins"], 3), round(v["total_error_law"], 3), round(v["p"], 4)) for k, v in out["learner"].items()})
    print("part correlations", out["parts8"]["rC"], out["parts8"]["rV"], "coverage at 0.9", dict(zip(lev.round(2), np.round(tot, 3)))[0.9], "factor", out["coverage"]["width90"])

if "decisions" in what:
    out = {}
    # number of rows needed for the reduction in error measured at 4, 8 and 16 times the sample size
    fine = np.exp(np.linspace(np.log(500), np.log(500 * 1024), 420))
    X = at(S, fine)
    s, q, E = S["n"] / 400, fine / 400, S["E"]
    fam, _ = Cv.fit_families(s, E, q)
    C = {"Twins": F.twins(X), "(total-error law)": F.total_error_law(X), "Power law, floor >= 0": Cv.clip(Cv.nnls_law(s, E, 1 / E, q)[0], E), "Power law": Cv.clip(fam["pow2"], E),
         "Gaussian process": Cv.clip(Cv.gp(s, E, q), E), "Local slope": Cv.clip(Cv.last_slope(s, E, q), E), "Median of 13 families": np.median(np.stack([Cv.clip(fam[k], E) for k in fam], 1), 1)}
    out["rows_needed"] = {}
    for m, G in C.items():
        r = []
        for i in range(len(E)):
            # the target is the reduction relative to the error at the sample size
            for j in (2, 3, 4):
                if np.isfinite(S["tE"][i, j]) and S["tE"][i, j] < 0.95 * S["tE"][i, 0]:
                    goal = G[i, 0] * S["tE"][i, j] / S["tE"][i, 0]
                    k = np.flatnonzero(G[i] <= goal)
                    r.append((S["did"][i], S["T"][j] / 500, (fine[k[0]] if len(k) else np.inf) / S["T"][j]))
        r = np.array(r)
        hit = (np.abs(np.log2(np.minimum(r[:, 2], 1e6))) <= 1).astype(float)
        T, ids = by_dataset(hit, r[:, 0])
        out["rows_needed"][m] = dict(within_factor_2=float(T.mean()), ci=boot(T).tolist(), datasets=T.tolist(), not_reached=float(np.isinf(r[:, 2]).mean()), n=len(r),
                              ratio=np.minimum(r[:, 2], 1e4).round(4).tolist(), mult=r[:, 1].tolist())
    a = np.array(out["rows_needed"]["Twins"]["datasets"])
    ms = [m for m in C if m != "Twins"]
    p = [wilcoxon(a - np.array(out["rows_needed"][m]["datasets"])).pvalue if np.any(a != np.array(out["rows_needed"][m]["datasets"])) else 1.0 for m in ms]
    for m, x, y in zip(ms, p, holm(p)):
        out["rows_needed"][m].update(p=float(x), holm=float(y))
    # map of rows x models: forecast surface and test errors of averages of K models trained on disjoint rows
    nn, KK = np.exp(np.linspace(np.log(500), np.log(16000), 60)), np.exp(np.linspace(0, np.log(8), 40))
    out["surface"] = {}
    for q_k in ("tree", "mlp"):
        i = np.flatnonzero((S["kind"] == q_k) & np.isfinite(S["tE"]).all(1) & np.isfinite(S["t4"][:, 1:5]).all(1))
        e = np.array([np.nanmean(np.abs(np.log(F.twins(sub(S, np.array([k])), K=4) / S["t4"][k])[0, 1:5])) for k in i])
        k = i[np.argsort(e)[len(i) // 2]]                           # the sample with the median error for averages of four
        R_ = F.parts(at(sub(S, np.array([k])), nn))
        c, v = R_["C"][0], R_["V"][0]
        G = np.load(f"{RAW}/raw_test_500/{S['did'][k]}_{q_k}.npz")
        pts = []
        for t in (500, 1000, 2000, 4000, 8000, 16000):
            g = G[f"G{t}"]
            m = len(g)
            tr, of = np.trace(g) / m, (g.sum() - np.trace(g)) / m / max(m - 1, 1)
            if float(G[f"ov{t}"]) == 0:
                pts += [(t, K_, float(tr / K_ + of * (1 - 1 / K_))) for K_ in (1, 2, 4, 8) if K_ <= m]
        out["surface"][q_k] = dict(dataset=str(S["name"][k]), n=nn.tolist(), K=KK.tolist(), C=c.tolist(), V=v.tolist(), points=pts, candidates=len(i), score=float(np.sort(e)[len(i) // 2]))
    out["average_gain"] = {}
    for q_k in LEARNERS:
        i = (S["kind"] == q_k) & np.isfinite(S["t4"][:, 1])
        true = 1 - S["t4"][i, 1] / S["tE"][i, 1]
        fore = 1 - F.twins(S, K=4)[i, 1] / F.twins(S)[i, 1]
        out["average_gain"][q_k] = dict(true=float(by_dataset(true, S["did"][i])[0].mean()), forecast=float(by_dataset(fore, S["did"][i])[0].mean()),
                                        t=by_dataset(true, S["did"][i])[0].tolist(), f=by_dataset(fore, S["did"][i])[0].tolist())
    # decisions on more data: reduction in error from N to 8 N rows
    ok = np.isfinite(S["tE"][:, 3])
    cut = 1 - S["tE"][ok, 3] / S["tE"][ok, 0]
    th = np.arange(0.05, 0.501, 0.025)
    out["more_data"] = dict(threshold=th.tolist(), base=[float(max((cut > t).mean(), (cut <= t).mean())) for t in th], methods={})
    pick = [m for m in P if m in ("Twins", "(total-error law)", "Power law, floor >= 0", "Power law", "Gaussian process", "LC-PFN prior", "Boosting on development data", "Boosting on LCDB", "Median of 13 families", "Last observed error")]
    acc = {}
    for m in pick:
        f = 1 - P[m][ok, 3] / P[m][ok, 0] if m != "Last observed error" else np.zeros(ok.sum())
        A_ = np.array([by_dataset(((f > t) == (cut > t)).astype(float), S["did"][ok])[0] for t in th])
        acc[m] = A_.mean(0)
        out["more_data"]["methods"][m] = dict(acc=A_.mean(1).tolist(), mean=float(A_.mean()), mae=float(by_dataset(np.abs(f - cut), S["did"][ok])[0].mean()),
                                          rho=float(spearmanr(f, cut)[0]) if m != "Last observed error" else 0.0)
    ms = [m for m in pick if m != "Twins"]
    p = [wilcoxon(acc["Twins"] - acc[m]).pvalue for m in ms]
    for m, a_, b_ in zip(ms, p, holm(p)):
        out["more_data"]["methods"][m].update(p=float(a_), holm=float(b_))
    out["more_data"]["n"] = int(ok.sum())
    dump("decisions", out)
    for m, v in sorted(out["more_data"]["methods"].items(), key=lambda t: -t[1]["mean"]):
        print(f"{m:26s} correct decisions {v['mean']:.3f} abs error of the cut {v['mae']:.3f} rho {v['rho']:.2f} holm {v.get('holm', np.nan):.3g}")
    for m, v in sorted(out["rows_needed"].items(), key=lambda t: -t[1]["within_factor_2"]):
        print(f"{m:26s} within a factor 2: {v['within_factor_2']:.3f} never reached {v['not_reached']:.3f} holm {v.get('holm', np.nan):.3g} n {v['n']}")
    print({k: (round(v["true"], 3), round(v["forecast"], 3)) for k, v in out["average_gain"].items()})

if "scope" in what:
    out = {}

    def panel(S_, extra=True):
        s, q, E = S_["n"] / S_["n"][-1], S_["T"] / S_["n"][-1], S_["E"]
        fam, _ = Cv.fit_families(s, E, q)
        c_ = lambda x: Cv.clip(x, E)
        R = {"Twins": F.twins(S_), "(total-error law)": F.total_error_law(S_), "Power law, floor >= 0": c_(Cv.nnls_law(s, E, 1 / E, q)[0]), "Gaussian process": c_(Cv.gp(s, E, q)),
             "Median of 13 families": np.median(np.stack([c_(fam[k]) for k in fam], 1), 1), "Local slope": c_(Cv.last_slope(s, E, q)), "Last observed error": np.repeat(E[:, -1:], len(q), 1),
             "LC-PFN prior": c_(Cv.lcpfn_posterior(S_["n"], E, S_["T"])[0])}
        return R

    # image networks: Brier score summed over ten classes
    I = arrays(load(f"{RAW}/raw_img_2000", 2000), 2000, (1, 2, 4, 8, 16))
    for k in ("E", "V", "C", "A", "Tr", "tE", "tC", "t4", "Dbig"):
        I[k] = I[k] * 10
    R = panel(I)
    unit = np.array([f"{a}|{b}" for a, b in zip(I["name"], I["kind"])])
    out["images"] = dict(methods={m: dict(mean=float(np.mean([F.score(p, I["tE"])[unit == u].mean() for u in np.unique(unit)])),
                                          units=[float(F.score(p, I["tE"])[unit == u].mean()) for u in np.unique(unit)],
                                          improvement_error=float(np.mean([F.score(p, I["tE"], True)[unit == u].mean() for u in np.unique(unit)]))) for m, p in R.items()},
                         units=np.unique(unit).tolist(), samples=int(I["sample"].max() + 1))
    fine = np.exp(np.linspace(np.log(100), np.log(32000), 140))
    out["images"]["curves"] = []
    for nm in ("MNIST", "Fashion-MNIST", "SVHN", "CIFAR-10"):
        i = np.flatnonzero((I["name"] == nm) & (I["kind"] == "cnn"))
        j = i[np.argsort(F.score(R["Twins"], I["tE"])[i])[len(i) // 2]]
        X = at(sub(I, np.array([j])), fine)
        R_ = F.parts(X)
        c, v = R_["C"], R_["V"]
        out["images"]["curves"].append(dict(name=nm, fine=fine.tolist(), n=I["n"].tolist(), T=I["T"].tolist(), C=c[0].tolist(), V=v[0].tolist(), floor=float(min(R_["floor"][0], c[0].min())),
                                            E=I["E"][j].tolist(), test_error=I["tE"][j].tolist(), power=Cv.clip(Cv.nnls_law(X["n"] / X["n"][-1], X["E"], 1 / X["E"], fine / X["n"][-1])[0], X["E"])[0].tolist(),
                                            score=float(F.score(R["Twins"], I["tE"])[j]), share=float(I["V"][j, 7] / I["E"][j, 7])))
    print({m: (round(v["mean"], 3), round(v["improvement_error"], 3)) for m, v in out["images"]["methods"].items()})
    print(out["images"]["units"], np.round(out["images"]["methods"]["Twins"]["units"], 3), np.round(out["images"]["methods"]["(total-error law)"]["units"], 3))

    # other sample sizes, eight datasets, 2 to 16 times the sample size
    out["size"] = {}
    ids = None
    for N in (125, 250, 500, 1000, 2000):
        rows = load(f"{RAW}/raw_size_{N}" if N != 500 else f"{RAW}/raw_development2_500", N)
        if N == 125:
            ids = {r["did"] for r in rows}
        rows = [r for r in rows if r["did"] in ids and r["sample"] < 2]
        Q = arrays(rows, N, (1, 2, 4, 8, 16))
        R = panel(Q)
        sc_ = {m: by_dataset(F.score(p, Q["tE"]), Q["did"])[0] for m, p in R.items()}
        out["size"][N] = {m: dict(mean=float(v.mean()), datasets=v.tolist()) for m, v in sc_.items()}
        print(N, len(rows), {m: round(v["mean"], 3) for m, v in out["size"][N].items()})
    out["size_datasets"] = len(ids)
    dump("scope", out)
