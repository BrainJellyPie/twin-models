"""Figures 2 to 7 from results/*.json.  python plot_from_npy.py [2 3 4 5 6 7]   (fig_method.py draws Figure 1)"""
import json
import os
import sys

import numpy as np
from scipy.stats import gaussian_kde

from figstyle import *

setup()
RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
J = lambda f: json.load(open(f"{RES}/{f}.json"))
Loc = mpl.ticker.MaxNLocator
plain = lambda a, x=False, y=False: [q.set_major_formatter(lambda v, _: f"{v:g}".replace("-", "\u2212")) for q, u in ((a.xaxis, x), (a.yaxis, y)) if u]


# ====================================================================================================== Figure 2
def fig2():
    K = J("kinship")
    fig = canvas(11.0)
    A = grid(fig, dict(a=(1.32, 6.52, 6.08, 3.92), b=(12.36, 6.52, 7.30, 3.34), c=(0.30, 0.98, 8.30, 4.00), d=(9.98, 0.98, 7.72, 4.00)))
    # a: similarity from shared rows
    a = A["a"]
    a.set_xlim(0, 1), a.set_ylim(0, 1)
    f, r = np.array(K["fine"]), np.array(K["r"])
    i = f <= 0.96
    fits = sorted(((np.array(K["learners"][q]["fit"])[i], q) for q in ORDER), key=lambda t: t[0][-1])
    low = 0 * f[i]
    for y, q in fits:                                                # tinted fan between neighboring learners
        grad_between(a, f[i], low, np.maximum(y, low), (LEARN[q], LEARN[q]), angle="h", a0=0.03, a1=0.34, z=1)
        low = np.maximum(y, low)
    a.plot([0, 1], [0, 1], color=INK, lw=2.4, ls=(0, (4, 3)), zorder=3)
    for y, q in fits:
        line(a, f[i], y, LEARN[q], lw=4.4, z=5)
        dots(a, r[1:8], np.array(K["learners"][q]["common"])[1:8], LEARN[q], s=100, z=8, lw=3)
    spread_labels(a, [(y[-1], SHORT[q], LEARN[q], True) for y, q in fits], 0.965, 1.035, 1.047, 0.142, lo=0.05, hi=0.965)
    a.set_xlabel("Fraction of training rows shared"), a.set_ylabel("Private part in common")
    a.set_xticks([0, 0.25, 0.5, 0.75, 1]), a.set_yticks([0, 0.25, 0.5, 0.75, 1]), plain(a, 1, 1)
    tag(fig, 0.12, 10.62, "a", "Similarity from shared rows")
    # b: orders of the private part
    a = A["b"]
    parts = [("additive", ("#EFC9A6", "#F6DFC8"), INK, "Single rows"), ("low", ("#D5734E", "#E39A78"), INK, "Pairs, triples"), ("high", ("#7A1420", "#9C2A30"), "white", "Four or more"), ("seed", ("#C6CCD2", "#DEE2E5"), INK, "Random")]
    a.set_xlim(0, 1), a.set_ylim(-0.5, 6.5)
    for i, q in enumerate(ORDER[::-1]):
        x0 = 0
        for k, c, tc, _ in parts:
            v = K["learners"][q][k]
            if v < 0.004:
                continue
            bar(a, x0, x0 + v, i - 0.40, i + 0.40, c)
            if x0:
                a.plot([x0, x0], [i - 0.40, i + 0.40], color="white", lw=2, zorder=4, solid_capstyle="butt")
            if v > 0.065:
                a.text(x0 + v / 2, i - 0.03, f"{100 * v:.0f}", color=tc, fontsize=FM, ha="center", va="center", zorder=6)
            x0 += v
    a.set_yticks(range(7)), a.set_yticklabels([LNAME[q] for q in ORDER[::-1]], fontsize=FM)
    a.tick_params(axis="y", length=0, pad=8), a.spines["left"].set_visible(False)
    a.set_xticks([0, 0.25, 0.5, 0.75, 1]), a.set_xticklabels(["0", "25", "50", "75", "100"]), a.set_xlabel("Share of the private part (%)")
    tag(fig, 9.60, 10.62, "b", "Sources of the private part")
    x = 10.02
    for (_, c, _, s), wd in zip(parts, (2.50, 2.74, 2.72, 1.0)):
        grad_poly(fig._bg, rounded(x, 10.00, 0.34, 0.30, 0.03), c, angle="h", z=4)
        fig._bg.text(x + 0.46, 10.14, s, fontsize=FM, va="center", ha="left")
        x += wd
    # c: estimates of the private part
    a = A["c"]
    names = [("No correction", "No correction", (STONE2, STONE), 1.10, "right"), ("Division by 1 - r", r"Divided by $\mathbf{1-}\mathbfit{r}$", (OCH3, OCH2), -1.10, "left"), ("Kinship correction", "Kinship correction", (MAD3, MAD), -1.10, "left")]
    g, kind = np.linspace(-1.12, 1.12, 700), np.array(K["recovery_kind"])
    a.set_xlim(-1.12, 1.12), a.set_ylim(-0.30, 2.80)
    for i, (n_, t_, c, xt, ha) in enumerate(names):
        v, y0 = np.array(K["recovery"][n_]), 2 - i
        d = gaussian_kde(v, 0.28)(g)
        d = d / d.max() * 0.76
        on = d > 0.004
        grad_between(a, g[on], y0, y0 + d[on], c, angle="v", z=3)
        a.plot(g[on], y0 + d[on], color=mix(c[1], INK, 0.35), lw=2.4, zorder=4)
        a.plot([-1.12, 1.12], [y0, y0], color=INK if i == 2 else LINE, lw=1.6, zorder=2)
        jit = np.random.default_rng(i).uniform(-0.205, -0.055, len(v))
        a.scatter(v, y0 + jit, s=46, color=[LEARN[k] for k in kind], lw=0, alpha=0.85, zorder=5)
        a.text(xt, y0 + 0.47, t_, fontsize=FT, fontweight="bold", ha=ha, va="center", zorder=8)
        a.text(xt, y0 + 0.20, f"Mean error {K['recovery_mean_abs'][n_]:.3f}", fontsize=FM, ha=ha, va="center", color=SUB, zorder=8)
    a.plot([0, 0], [-0.28, 2.80], color=INK, lw=2.2, ls=(0, (4, 3)), zorder=6)
    a.set_yticks([]), a.spines["left"].set_visible(False)
    tk = np.array([0.5, 1, 2])
    a.set_xticks(np.log(tk)), a.set_xticklabels(["0.5", "1", "2"]), a.set_xlabel("Estimate divided by reference")
    tag(fig, 0.12, 5.18, "c", "Estimates of the private part")
    # d: private fraction against training rows
    a = A["d"]
    sz = np.array(K["share_sizes"], float)
    i = sz <= 4000
    a.set_xscale("log"), a.set_xlim(23, 4250), a.set_ylim(0, 0.68)
    for q in ORDER:
        m, se = np.array(K["share"][q]["mean"])[i], np.array(K["share"][q]["se"])[i]
        a.fill_between(sz[i], m - se, m + se, color=LEARN[q], alpha=0.20, lw=0, zorder=2)
        line(a, sz[i], m, LEARN[q], lw=4.4)
        dots(a, sz[i], m, LEARN[q], s=100, lw=3)
    spread_labels(a, [(K["share"][q]["mean"][int(i.sum()) - 1], SHORT[q], LEARN[q], True) for q in ORDER], 0.995, 1.040, 1.050, 0.062, lo=0.008)
    a.set_xticks([25, 100, 400, 1600]), a.set_xticklabels(["25", "100", "400", "1,600"]), a.xaxis.set_minor_locator(mpl.ticker.NullLocator())
    a.set_yticks([0, 0.2, 0.4, 0.6]), a.set_yticklabels(["0", "20", "40", "60"])
    a.set_xlabel("Training rows"), a.set_ylabel("Private fraction (%)")
    tag(fig, 9.00, 5.18, "d", "Private fraction of the error")
    return fig


# ====================================================================================================== Figure 3
PRETTY = {"Boosting on development data": "Boosting on development data", "Boosting on LCDB": "Boosting on LCDB", "Power law, floor >= 0": "Power law, floor ≥ 0", "Joint fit, training and held-out": "Joint fit, training and held-out",
          "Morgan-Mercer-Flodin": "Morgan–Mercer–Flodin", "Pooled linear, two parts": "Pooled linear, two parts", "Pooled linear, total error": "Pooled linear, total error", "Last observed error": "Last observed error", "Best family, held-out sizes": "Best family, held-out sizes"}
nice = lambda m: PRETTY.get(m, m)


def fig3():
    R, Q = J("forecasting")["test"], J("cross_fit")
    L, F_ = R["forecast_error"], R["improvement_error"]
    FT_ = F_
    comp = sorted((m for m in L if not m.startswith("(")), key=lambda m: L[m]["mean"])
    n, me = len(comp), comp.index("Twins")
    fig = canvas(11.2)
    A = grid(fig, dict(a=(4.62, 0.98, 3.15, 9.52), b=(8.02, 0.98, 3.15, 9.52), c=(12.62, 6.58, 7.06, 3.92), d=(12.62, 0.72, 7.06, 4.32)))
    bg, x_l = fig._bg, 0.10
    pitch = 9.52 / (n + 0.1)
    for i in range(n):                                               # rows of the method list
        yc = 0.98 + 9.52 - (i + 0.55) * pitch
        if i == me or i % 2 == 0:
            bg.add_patch(plt.Rectangle((x_l, yc - pitch / 2), 11.17 - x_l, pitch, fc=OCH3 if i == me else "#F5F2EB", ec="none", zorder=0))
    for k_, D_, cut, tk in (("a", L, 0.98, (0.15, 0.3, 0.6)), ("b", F_, 0.68, (0.1, 0.2, 0.4))):
        a = A[k_]
        a.patch.set_alpha(0)
        x0 = min(D_[m]["ci"][0] for m in comp) * 0.93
        a.set_xscale("log"), a.set_xlim(x0, cut), a.set_ylim(n - 0.45, -0.55)
        o_ = np.log([D_[m]["mean"] for m in comp if m != "Twins"])
        for i, m in enumerate(comp):
            v = D_[m]
            t = 0 if i == me else (np.log(v["mean"]) - o_.min()) / (np.log(cut) - o_.min())
            c = MAD if i == me else cmap(PRU, PRU2, "#8FB0C8")(float(np.clip(t, 0, 0.999)))
            if v["mean"] > cut:                                      # beyond the axis: arrow head and value
                a.scatter([cut / 1.045], [i], marker=">", s=190, color=c, zorder=5, clip_on=False, lw=0)
                a.text(cut / 1.14, i, f"{v['mean']:.2g}", fontsize=FS - 1, ha="right", va="center", color=INK, zorder=5)
                continue
            a.plot([v["ci"][0], min(v["ci"][1], cut)], [i, i], color=c, lw=9 if i != me else 11, alpha=0.36, solid_capstyle="butt", zorder=2)
            a.scatter(v["mean"], i, s=175 if i != me else 300, color=c, edgecolors="white", linewidths=2.2, zorder=4)
        a.set_yticks([]), a.spines["left"].set_visible(False)
        a.set_xticks(tk), a.set_xticklabels([f"{t:g}" for t in tk]), a.xaxis.set_minor_locator(mpl.ticker.NullLocator())
        a.grid(axis="x", color=LINE, lw=1.4)
        a.set_xlabel("Error (log scale)")
    for i, m in enumerate(comp):
        bg.text(4.50, 0.98 + 9.52 - (i + 0.55) * pitch - 0.01, nice(m), fontsize=22, ha="right", va="center", fontweight="bold" if i == me else "normal", color=MAD if i == me else INK)
    bg.plot([1.55, 2.21], [0.40, 0.40], color=PRU2, alpha=0.40, lw=11, solid_capstyle="butt", zorder=3), bg.scatter([1.88], [0.40], s=175, color=PRU2, edgecolors="white", linewidths=2.2, zorder=4)
    bg.text(4.50, 0.39, "Mean, 95% CI", fontsize=FM, ha="right", va="center")
    tag(fig, 0.12, 10.72, "a", "Forecast error")
    tag(fig, 7.20, 10.72, "b", "Improvement error")
    # c: improvement error by training size
    a, H = A["c"], Q["improvement_error_by_size_long"]
    x = np.arange(1, 6)
    show = [("Power law, floor >= 0", STONE, "Power law, floor ≥ 0"), ("(total-error law)", PRU2, "Total-error law"), ("Boosting on the other folds", VIR2, "Boosting"), ("Twins", MAD, "Twins"), ("(boosting on the other folds, with twins)", OCH, "Boosting + twins")]
    a.set_xlim(0.88, 5.08), a.set_ylim(0, 0.29)
    for hi, lo, c in (("(total-error law)", "Twins", MAD), ("Boosting on the other folds", "(boosting on the other folds, with twins)", OCH)):
        grad_between(a, x, np.array(H[lo])[1:], np.array(H[hi])[1:], (c, c), angle="h", a0=0.05, a1=0.28, z=1)
    for m, c, _ in show:
        y, us = np.array(H[m])[1:], m == "Twins"
        line(a, x, y, c, lw=6 if us else 4.2, z=7 if us else 5)
        dots(a, x, y, c, s=190 if us else 115, z=8 if us else 6, lw=3.6 if us else 3)
    key_lines(a, [(t, c, 6 if m == "Twins" else 4.2, 150 if m == "Twins" else 100, m == "Twins") for m, c, t in show], 0.025, 0.955, 0.090, 0.085)
    a.set_xticks(x), a.set_xticklabels([rf"{k}$\times$" for k in (2, 4, 8, 16, 32)]), a.set_yticks([0, 0.1, 0.2]), plain(a, y=1)
    a.set_xlabel("Training rows relative to the sample"), a.set_ylabel("Improvement error")
    tag(fig, 11.46, 10.72, "c", "Improvement error by size")
    # d: change on every dataset
    a, T = A["d"], Q["improvement_error_datasets"]
    d = np.sort(100 * (np.array(T["Twins"]) / np.array(T["(total-error law)"]) - 1))
    a.set_xlim(-0.7, len(d) - 0.3), a.set_ylim(d.min() * 1.06, d.max() * 1.12)
    for i, v in enumerate(d):
        bar(a, i - 0.41, i + 0.41, 0, v, (PRU3, PRU) if v < 0 else (MAD3, MAD), angle="v")
    a.axhline(0, color=INK, lw=LAX, zorder=5)
    a.spines["bottom"].set_visible(False), a.set_xticks([]), a.set_yticks([-60, -40, -20, 0, 20, 40]), plain(a, y=1)
    a.set_ylabel("Change in error (%)"), a.set_xlabel("Datasets, sorted by the change", labelpad=4)
    for y_, s_, c in ((0.925, f"Better on {(d < 0).sum()} of {len(d)} datasets", PRU), (0.835, f"Median change \u2212{-np.median(d):.0f}%", INK)):
        a.text(0.045, y_, s_, transform=a.transAxes, fontsize=FL, color=c, fontweight="bold" if c != INK else "normal", ha="left", va="center")
    tag(fig, 11.46, 5.26, "d", "Improvement error by dataset")
    u = L["(total-error law)"]
    pv = lambda x: f"{x:.2f}" if x >= 0.095 else f"{x:.3f}" if x >= 0.001 else r"%s\times10^{%d}" % tuple(f(z) for f, z in zip((str, int), f"{x:.1e}".split("e")))
    return fig


# ====================================================================================================== Figures 4 and 7, layered curves
TN = {"Airlines_DepDelay_1M": "airline delays", "particulate-matter-ukair-2017": "air pollution", "medical_charges": "medical charges", "SGEMM_GPU_kernel_performance": "GPU kernels",
      "nyc-taxi-green-dec-2016": "taxi tips", "Allstate_Claims_Severity": "insurance claims", "video_transcoding": "video transcoding", "wave_energy": "wave energy", "bank-marketing": "bank marketing",
      "Diabetes130US": "hospital readmission", "house_16H": "house prices", "health_insurance": "health insurance", "fps_benchmark": "game frame rate", "seattlecrime6": "crime reports", "road-safety": "road safety",
      "covertype": "forest cover", "numerai28.6": "stock ranks", "MiniBooNE": "neutrino events", "Higgs": "Higgs events", "diamonds": "diamond prices", "albert": "albert", "jannis": "jannis", "nomao": "place matching",
      "kick": "car auctions", "Amazon_employee_access": "employee access", "black_friday": "store purchases", "OnlineNewsPopularity": "news popularity", "Click_prediction_small": "ad clicks",
      "Buzzinsocialmedia_Twitter": "Twitter buzz", "porto-seguro": "driver insurance", "first-order-theorem-proving": "theorem proving", "GesturePhaseSegmentationProcessed": "gesture phases",
      "jungle_chess_2pcs_raw_endgame_complete": "jungle chess", "letter": "letters", "okcupid-stem": "dating profiles", "optdigits": "scanned digits", "pendigits": "pen digits", "satimage": "satellite image",
      "wall-robot-navigation": "robot navigation"}
tname = lambda s: (lambda t: t[0].upper() + t[1:])(TN.get(s, s.replace("_", " ").replace("-", " ")[:20]))
LAYERS = ((PRU, "#1F4E7A"), ("#7FA9C6", "#C3D7E4"), ("#B8443A", "#E9B79F"))       # permanent, shrinking, private
GOLD = "#E8B64C"


def legend_row(fig, y):
    """Key of the layered learning curves: seven entries with equal gaps over the full width."""
    bg, R_ = fig._bg, fig.canvas.get_renderer()
    it = [("Private", 0.46), ("Shared, decreasing", 0.46), ("Shared, floor", 0.46), ("Sample", 0.26), ("Test error", 0.30), ("Twins", 0.62), ("Power law, floor ≥ 0", 0.68)]
    tx = [bg.text(0, y - 0.01, s_, fontsize=FM, va="center", fontweight="bold" if s_ == "Twins" else "normal") for s_, _ in it]
    wd = [w_ + 0.13 + t.get_window_extent(R_).width / fig.dpi for t, (_, w_) in zip(tx, it)]
    gap, x = (W - 0.24 - sum(wd)) / (len(it) - 1), 0.12
    for k, (t, (_, w_), d) in enumerate(zip(tx, it, wd)):
        if k < 3:
            grad_poly(bg, rounded(x, y - 0.15, w_, 0.30, 0.03), LAYERS[2 - k], angle="v", z=4)
        elif k < 5:
            bg.scatter([x + w_ / 2], [y], s=(MS, 210)[k - 3], color=("white", GOLD)[k - 3], edgecolors=INK, linewidths=(3.2, 2.8)[k - 3], marker="oD"[k - 3], zorder=5)
        else:
            bg.plot([x, x + w_], [y, y], color=INK, lw=(LW, 3.4)[k - 5], ls=("-", (0, (1.2, 1.4)))[k - 5])
        t.set_x(x + w_ + 0.13)
        x += d + gap


def layers(a, x, C, V, fl, power, n, E, T, test_error, N, name=None):
    """One layered learning curve."""
    a.set_xscale("log"), a.set_xlim(x[0], x[-1] * 1.03)
    a.set_ylim(0, 1.05 * max(max(E), (C + V).max(), max(test_error)))
    for lo, hi, col in ((0 * C, 0 * C + fl, LAYERS[0]), (0 * C + fl, C, LAYERS[1]), (C, C + V, LAYERS[2])):
        grad_between(a, x, lo, hi, col, z=2)
    for y in (0 * C + fl, C):
        a.plot(x, y, color="white", lw=1.8, zorder=3)
    a.plot(x, power, color=INK, lw=3.6, ls=(0, (1.2, 1.4)), zorder=4, path_effects=[pe.Stroke(linewidth=6.6, foreground="white"), pe.Normal()])
    line(a, x, C + V, INK, lw=LW, z=5, case=4)
    a.axvline(N, color="white", lw=3.4, zorder=3.5), a.axvline(N, color=INK, lw=1.8, ls=(0, (4, 3)), zorder=3.6)
    a.scatter(n, E, s=MS, color="white", edgecolors=INK, linewidths=3.2, zorder=7, clip_on=False)
    a.scatter(T, test_error, s=210, color=GOLD, edgecolors=INK, linewidths=2.8, marker="D", zorder=8, clip_on=False)
    a.set_xticks([100, 1000, 10000]), a.set_xticklabels(["100", "1,000", "10,000"]), a.xaxis.set_minor_locator(mpl.ticker.NullLocator())
    a.yaxis.set_major_locator(Loc(4, steps=[1, 2, 5, 10])), plain(a, y=1), a.tick_params(axis="y", pad=6)
    if name:
        deep = fl > 0.17 * a.get_ylim()[1]                           # white on the dark floor, ink above it where the floor is too thin
        a.text(0.965, 0.045 if deep else fl / a.get_ylim()[1] + 0.03, name, transform=a.transAxes, ha="right", va="bottom", fontsize=FM, color="white" if deep else INK, zorder=9)


def fig4():
    G = J("gallery")
    fig = canvas(10.6)
    w, h, gx = 4.00, 3.46, 0.87
    X0, Y0 = [1.02 + k * (w + gx) for k in range(4)], [5.98, 0.98]
    x, T, n = np.array(G["fine"]), np.array(G["T"]), np.array(G["n"])
    keep, big = x >= 97, n >= 99
    for k, c in enumerate(G["cases"]):
        X, Y = X0[k % 4], Y0[k // 4]
        a = grid(fig, dict(a=(X, Y, w, h)))["a"]
        layers(a, x[keep], np.array(c["C"])[keep], np.array(c["V"])[keep], c["floor"], np.array(c["power"])[keep], n[big], np.array(c["E"])[big], T, c["test_error"], 500, tname(c["dataset"]))
        if k % 4 == 0:
            a.set_ylabel("Test error", labelpad=1)
        a.set_xlabel("Training rows", labelpad=3)
        tag(fig, X - (0.92 if k % 4 == 0 else 0.52), Y + h + 0.20, "abcdefg"[k], LNAME[c["kind"]])
    # h: forecast against test error
    a = grid(fig, dict(a=(X0[3] + 0.76, Y0[1], w - 0.76, h)))["a"]
    f, t = np.array(G["scatter"]["f"]), np.array(G["scatter"]["t"])
    lo, hi = np.log10(min(f.min(), t.min())) - 0.16, np.log10(max(f.max(), t.max())) + 0.06       # every forecast is inside
    a.set_xlim(lo, hi), a.set_ylim(lo, hi)
    a.plot([lo, hi], [lo, hi], color=INK, lw=2.2, ls=(0, (4, 3)), zorder=2)
    a.hexbin(np.log10(t), np.log10(f), gridsize=34, extent=(lo, hi, lo, hi), cmap=EMBER, mincnt=1, bins="log", linewidths=0.4, edgecolors="white", zorder=3)
    a.set_xlim(lo, hi), a.set_ylim(lo, hi)
    tk = [0.01, 1]
    for q in (a.xaxis, a.yaxis):
        q.set_ticks(np.log10(tk)), q.set_ticklabels([f"{v:g}" for v in tk])
    a.set_xlabel("Test error", labelpad=3), a.set_ylabel("Forecast", labelpad=5)
    tag(fig, X0[3] - 0.52, Y0[1] + h + 0.20, "h", "All forecasts")
    legend_row(fig, 10.33)
    S_ = G["scatter"]
    return fig


# ====================================================================================================== Figure 5
def fig5():
    M = J("mechanism")
    fig = canvas(10.9)
    A = grid(fig, dict(a=(1.48, 6.36, 4.74, 3.98), b=(9.32, 6.36, 3.72, 3.98), c=(15.80, 6.36, 3.86, 3.98), d=(1.80, 0.98, 7.90, 3.82), e=(12.02, 0.98, 7.72, 3.82)))
    # a: both parts forecast separately
    a, P8 = A["a"], M["parts8"]
    Cf, Ct, Vf, Vt = (np.array(P8[k]) for k in ("Cf", "Ct", "Vf", "Vt"))
    lo, hi = np.log10(min(v.min() for v in (Cf, Ct, Vf, Vt))) - 0.12, np.log10(max(Ct.max(), Cf.max(), Vt.max())) + 0.14
    a.set_xlim(lo, hi), a.set_ylim(lo, hi)
    a.plot([lo, hi], [lo, hi], color=INK, lw=2.2, ls=(0, (4, 3)), zorder=3)
    for x, y, c, mk, z in ((Vt, Vf, MAD2, "o", 4), (Ct, Cf, PRU2, "D", 5)):
        a.scatter(np.log10(x), np.log10(y), s=105 if mk == "o" else 80, marker=mk, color=mix(c, "#FFFFFF", 0.12), edgecolors="white", linewidths=1.3, alpha=0.92, zorder=z)
    tk = [1e-4, 1e-2, 1]
    a.set_xticks(np.log10(tk)), a.set_yticks(np.log10(tk)), a.set_xticklabels(["0.0001", "0.01", "1"]), a.set_yticklabels(["0.0001", "0.01", "1"])
    a.set_xlabel("Measured at 4,000 rows"), a.set_ylabel("Forecast", labelpad=0)
    for yy, s_, c, mk in ((0.93, "Shared part", PRU2, "D"), (0.82, "Private part", MAD2, "o")):
        a.scatter([0.055], [yy], s=130 if mk == "o" else 100, marker=mk, color=c, transform=a.transAxes, zorder=9)
        a.text(0.105, yy - 0.004, s_, transform=a.transAxes, fontsize=FM, fontweight="bold", color=mix(c, INK, 0.2), va="center", zorder=9)
    tag(fig, 0.12, 10.54, "a", "Forecast of each part")
    # b: ablation, both scores
    a, AB = A["b"], J("supplementary")["ablation"]
    lab = {"(copying type only)": "Copying type only", "(division by 1 - r)": "Division by $1-r$", "(total-error law)": "Total-error law", "(averaging type only)": "Averaging type only", "(disjoint pairs only)": "Separate rows only", "(no correction)": "No correction"}
    it = sorted(lab, key=lambda k: -AB[k]["forecast_error"]["change"] - AB[k]["improvement_error"]["change"])
    ci = [AB[k][t]["ci"] for k in it for t in ("forecast_error", "improvement_error")]
    a.set_xlim(min(c[0] for c in ci) * 1.04, max(c[1] for c in ci) * 1.02), a.set_ylim(len(it) - 0.5, -0.5)
    for i, k in enumerate(it):
        for t, y, g_ in (("forecast_error", i - 0.20, ("#A9C3D4", PRU2)), ("improvement_error", i + 0.20, (MAD3, MAD))):
            v = AB[k][t]
            bar(a, 0, v["change"], y - 0.18, y + 0.18, g_)
            a.plot(v["ci"], [y, y], color=INK, lw=2.0, zorder=5, solid_capstyle="butt")
            a.scatter([v["change"]], [y], s=70, color="white", edgecolors=INK, linewidths=2.0, zorder=6)
    a.axvline(0, color=INK, lw=LAX, zorder=6)
    a.set_yticks(range(len(it))), a.set_yticklabels([lab[k] for k in it], fontsize=FM)
    a.tick_params(axis="y", length=0, pad=6), a.spines["left"].set_visible(False)
    a.set_xticks([0, 20, 40]), a.set_xlabel("Increase in error (%)")
    for yy, t_, c in ((0.215, "Forecast", PRU2), (0.095, "Improvement", MAD)):
        a.add_patch(plt.Rectangle((0.475, yy - 0.032), 0.075, 0.064, transform=a.transAxes, fc=c, ec="none", zorder=7))
        halo(a.text(0.575, yy - 0.004, t_, transform=a.transAxes, fontsize=FS, color=INK, va="center", zorder=8), 4)
    tag(fig, 6.70, 10.54, "b", "Components replaced")
    # c: coverage
    a, C = A["c"], M["coverage"]
    x = np.r_[0, C["nominal"], 1]
    a.set_xlim(0, 1), a.set_ylim(0, 1)
    grad_between(a, x, np.r_[0, C["lo"], 1], np.r_[0, C["hi"], 1], ("#DCE7EE", "#9DBBD0"), z=2)
    a.plot([0, 1], [0, 1], color=INK, lw=2.2, ls=(0, (4, 3)), zorder=3)
    line(a, x, np.r_[0, C["dataset_mean"], 1], PRU, lw=LW)
    for q in (a.xaxis, a.yaxis):
        q.set_ticks([0, 0.25, 0.5, 0.75, 1]), q.set_ticklabels(["0", "25", "50", "75", "100"])
    a.set_xlabel("Interval level (%)"), a.set_ylabel("Coverage (%)", labelpad=0)
    tag(fig, 14.52, 10.54, "c", "Interval coverage")
    # d: probability of the copying type
    a = A["d"]
    o = sorted(ORDER, key=lambda q: np.mean(M["copying"][q]))
    g = np.linspace(0, 1, 500)
    a.set_xlim(0, 1), a.set_ylim(-0.02, 7.55)
    for i, q in enumerate(o):
        v = np.array(M["copying"][q])
        d = gaussian_kde(np.r_[v, -v, 2 - v], 0.045)(g)             # reflected at both ends
        d = d / d.max() * 1.42
        z = 10 - i
        a.fill_between(g, i, i + d, color="white", zorder=z - 0.05, lw=0)
        grad_between(a, g, i, i + d, ("#F0DDB4", "#DDA94A", "#B8443A", "#7A1420"), angle="h", z=z, ext=(0, 1, i, i + 1.5))
        a.plot(g, i + d, color="white", lw=5, zorder=z + 0.1), a.plot(g, i + d, color=INK, lw=2.0, zorder=z + 0.15)
        a.plot([0, 1], [i, i], color=INK, lw=1.4, zorder=z + 0.2)
        a.scatter([v.mean()], [i + 0.15], s=MS2 + 15, color="white", edgecolors=INK, linewidths=2.8, zorder=30, clip_on=False)
    a.set_yticks(np.arange(7) + 0.28), a.set_yticklabels([SHORT[q] for q in o], fontsize=FM)
    a.tick_params(axis="y", length=0, pad=12), a.spines["left"].set_visible(False), a.spines["bottom"].set_visible(False)
    a.set_xticks([0, 0.25, 0.5, 0.75, 1]), plain(a, 1), a.set_xlabel("Posterior probability")
    tag(fig, 0.12, 5.00, "d", "Probability of the copying type")
    # e: by learner
    a, L = A["e"], M["learner"]
    o = sorted(ORDER, key=lambda q: L[q]["total_error_law"] - L[q]["twins"])
    top = max(max(L[q]["total_error_law"], L[q]["twins"]) for q in ORDER)
    a.set_xlim(0, top * 1.05), a.set_ylim(-0.55, 6.55)
    for i, q in enumerate(o):
        x0, x1 = L[q]["twins"], L[q]["total_error_law"]
        if i % 2 == 0:
            grad_poly(a, [(0, i - 0.5), (top * 1.05, i - 0.5), (top * 1.05, i + 0.5), (0, i + 0.5)], ("#F4F1EA", "#FAF8F4"), angle="h", z=0)
        a.plot([0, min(x0, x1)], [i, i], color=LINE, lw=2, zorder=1)
        bar(a, x0, x1, i - 0.13, i + 0.13, (MAD2, PRU3), z=2)
        dy = 0.19 if abs(x0 - x1) < 0.035 * top else 0               # separate the two marks when they would hide each other
        a.scatter([x1], [i - dy], s=190, color=PRU2, marker="D", edgecolors="white", linewidths=2.2, zorder=5)
        a.scatter([x0], [i + dy], s=280, color=MAD, edgecolors="white", linewidths=2.2, zorder=6)
    a.set_yticks(range(7)), a.set_yticklabels([SHORT[q] for q in o], fontsize=FM)
    a.tick_params(axis="y", length=0, pad=8), a.spines["left"].set_visible(False)
    a.set_xticks([0, 0.1, 0.2, 0.3]), plain(a, 1), a.set_xlabel("Forecast error")
    bg = fig._bg
    bg.scatter([15.62], [5.10], s=280, color=MAD, edgecolors="white", linewidths=2.2), bg.text(15.82, 5.09, "Twins", fontsize=FM, fontweight="bold", color=MAD, va="center")
    bg.scatter([17.24], [5.10], s=190, color=PRU2, marker="D", edgecolors="white", linewidths=2.2), bg.text(17.42, 5.09, "Total-error law", fontsize=FM, fontweight="bold", color=PRU2, va="center")
    tag(fig, 10.32, 5.00, "e", "Error by algorithm")
    nt = M["learner"]["tree"]["datasets"]
    return fig


# ====================================================================================================== Figure 6
def fig6():
    Dn, F_ = J("decisions"), J("forecasting")["test"]
    Hh = 11.2
    fig = canvas(Hh)
    for k, (q, ttl) in enumerate((("tree", "Error surface of a decision tree"), ("mlp", "Error surface of a neural network"))):
        S_, x0 = Dn["surface"][q], 0.05 + k * 9.98
        a = fig.add_axes([x0 / W, 5.30 / Hh, 9.92 / W, 5.86 / Hh], projection="3d", zorder=3, computed_zorder=False)
        a.patch.set_alpha(0)
        n_, K_ = np.array(S_["n"]), np.array(S_["K"])
        N_, KK = np.meshgrid(np.log2(n_ / 500), np.log2(K_), indexing="ij")
        Z = np.array(S_["C"])[:, None] + np.array(S_["V"])[:, None] / K_[None]
        pts = np.array(S_["points"])
        lo, hi = min(Z.min(), pts[:, 2].min()), max(Z.max(), pts[:, 2].max())
        base = lo - 0.20 * (hi - lo)
        a.contourf(N_, KK, Z, 14, zdir="z", offset=base, cmap=RELIEF, alpha=0.42, vmin=Z.min(), vmax=Z.max(), zorder=1)
        a.contour(N_, KK, Z, 14, zdir="z", offset=base, colors="white", linewidths=1.0, zorder=2)
        a.plot_surface(N_, KK, Z, cmap=RELIEF, rstride=1, cstride=1, lw=0, antialiased=False, vmin=Z.min(), vmax=Z.max(), rasterized=True, zorder=4)
        for i in np.linspace(0, len(n_) - 1, 6).round().astype(int):
            a.plot(N_[i], KK[i], Z[i] + 0.003 * (hi - lo), color="white", lw=1.5, alpha=0.75, zorder=5)
        for j in np.linspace(0, len(K_) - 1, 4).round().astype(int):
            a.plot(N_[:, j], KK[:, j], Z[:, j] + 0.003 * (hi - lo), color="white", lw=1.5, alpha=0.75, zorder=5)
        px, py = np.log2(pts[:, 0] / 500), np.log2(pts[:, 1])
        fz = np.interp(pts[:, 0], n_, S_["C"]) + np.interp(pts[:, 0], n_, S_["V"]) / pts[:, 1]
        for u, v, z, f in zip(px, py, pts[:, 2], fz):
            a.plot([u, u], [v, v], [f, z], color=INK, lw=2.4, zorder=8)
        a.scatter(px, py, pts[:, 2], s=165, color=GOLD, edgecolors=INK, linewidths=2.4, depthshade=False, zorder=9)
        a.set_xticks(range(6)), a.set_xticklabels(["500", "", "2,000", "", "8,000", ""], fontsize=FS), a.set_yticks(range(4)), a.set_yticklabels(["1", "2", "4", "8"], fontsize=FS)
        a.zaxis.set_major_locator(Loc(4, steps=[1, 2, 5, 10])), a.tick_params(axis="z", labelsize=FS, pad=6), a.tick_params(axis="x", pad=0), a.tick_params(axis="y", pad=0)
        a.zaxis.set_major_formatter(lambda v, _: f"{v:g}" if v >= lo - 0.02 else "")
        a.set_xlabel("Rows per model", fontsize=FL, labelpad=16), a.set_ylabel("Models averaged", fontsize=FL, labelpad=13), a.set_zlabel("Test error", fontsize=FL, labelpad=11)
        for q_ in (a.xaxis, a.yaxis, a.zaxis):
            q_.set_pane_color((1, 1, 1, 0)), q_.line.set_color(INK), q_.line.set_linewidth(1.6), q_._axinfo["grid"].update(color=LINE, linewidth=1.2)
        for art in list(a.collections) + list(a.lines):
            art.set_clip_on(False)
        a.set_xlim(0, 5), a.set_ylim(0, 3), a.set_zlim(base, hi), a.view_init(20, 45), a.set_box_aspect((2.1, 2.1, 0.98), zoom=1.27)
        tag(fig, 0.12 + 9.98 * k, 10.72, "ab"[k], ttl)
    A = grid(fig, dict(c=(3.36, 0.98, 3.16, 3.46), d=(8.12, 0.98, 3.28, 3.46), e=(14.88, 0.98, 4.90, 3.46)))
    # c: error of averages of four
    a, L = A["c"], J("supplementary")["average"]
    ms = [m for m in sorted(L, key=lambda m: L[m]["mean"]) if m != "Power law, floor >= 0, scaled"][:8]
    a.set_ylim(len(ms) - 0.5, -0.5), a.set_xlim(0, max(L[m]["ci"][1] for m in ms) * 1.02)
    for i, m in enumerate(ms):
        v = L[m]
        bar(a, 0, v["mean"], i - 0.37, i + 0.37, (MAD3, MAD) if m == "Twins" else ("#DFE8EE", "#7FA3BD"))
        a.plot(v["ci"], [i, i], color=INK, lw=2.6, zorder=5, solid_capstyle="butt")
        for e in v["ci"]:
            a.plot([e, e], [i - 0.13, i + 0.13], color=INK, lw=2.6, zorder=5)
    nm = {"Twins": "Twins", "(total-error law), scaled": "Total-error law", "Boosting on development data, scaled": "Boosting", "LC-PFN prior, scaled": "LC-PFN prior", "Last observed error, scaled": "Last observed error",
          "Power law, floor >= 0": "Power law, floor ≥ 0", "Joint fit, training and held-out, scaled": "Joint fit", "Boosting on LCDB, scaled": "Boosting on LCDB"}
    a.set_yticks(range(len(ms))), a.set_yticklabels([nm[m] for m in ms], fontsize=FM)
    t = a.get_yticklabels()[ms.index("Twins")]
    t.set_fontweight("bold"), t.set_color(MAD)
    a.tick_params(axis="y", length=0, pad=6), a.spines["left"].set_visible(False)
    a.set_xticks([0, 0.2, 0.4]), plain(a, 1), a.set_xlabel("Forecast error")
    tag(fig, 0.12, 4.66, "c", "Average of four models")
    # d: benefit of averaging
    a, B = A["d"], Dn["average_gain"]
    hi = 2 + 100 * max(max(max(B[q]["t"]), max(B[q]["f"])) for q in ORDER)
    a.set_xlim(-2, hi), a.set_ylim(-2, hi)
    a.plot([-2, hi], [-2, hi], color=INK, lw=2.2, ls=(0, (4, 3)), zorder=3)
    for q in ORDER:
        a.scatter(100 * np.array(B[q]["t"]), 100 * np.array(B[q]["f"]), s=62, color=LEARN[q], alpha=0.50, lw=0, zorder=4)
    for q in ORDER:
        a.scatter([100 * B[q]["true"]], [100 * B[q]["forecast"]], s=330, color=LEARN[q], edgecolors="white", linewidths=2.4, zorder=6)
    for q, y_ in zip(sorted(ORDER, key=lambda q: -B[q]["true"]), np.linspace(0.945, 0.055, 7)):   # color key in the order of the points
        a.scatter([1.075], [y_], s=210, color=LEARN[q], transform=a.transAxes, clip_on=False, zorder=8)
        a.text(1.135, y_ - 0.004, SHORT[q], transform=a.transAxes, fontsize=FM, color=INK, va="center", zorder=8)
    a.set_xticks(range(0, int(hi), 20)), a.set_yticks(range(0, int(hi), 20))
    a.set_xlabel("Measured reduction (%)"), a.set_ylabel("Forecast reduction (%)", labelpad=2)
    tag(fig, 6.94, 4.66, "d", "Gain from averaging")
    # e: correct decisions
    a, Wt = A["e"], J("supplementary")["decisions"]
    th = 100 * np.array(Wt["threshold"])
    show = [("Twins", MAD, "Twins"), ("(total-error law)", PRU2, "Total-error law"), ("Boosting on development data", VIR2, "Boosting"), ("Joint fit, training and held-out", OCH2, "Joint fit"), ("Power law, floor >= 0", STONE, "Power law, floor ≥ 0")]
    a.set_xlim(5, 50), a.set_ylim(54, 90)
    y0 = 100 * np.array(Wt["methods"]["(total-error law)"]["acc"])
    grad_between(a, th, y0, 100 * np.array(Wt["methods"]["Twins"]["acc"]), (MAD3, MAD3), a0=0.25, a1=0.45, z=1)
    for m, c, _ in show[::-1]:
        line(a, th, 100 * np.array(Wt["methods"][m]["acc"]), c, lw=6 if m == "Twins" else 4.2, z=7 if m == "Twins" else 5)
    key_lines(a, [(t, c, 6 if m == "Twins" else 4.2, 0, m == "Twins") for m, c, t in show], 0.22, 0.405, 0.088, 0.10)
    a.set_xticks([10, 20, 30, 40, 50]), a.set_yticks([60, 70, 80, 90])
    a.set_xlabel("Required reduction (%)"), a.set_ylabel("Correct decisions (%)")
    tag(fig, 13.66, 4.66, "e", "Decisions on more data")
    St, Sm, AV = Dn["surface"]["tree"], Dn["surface"]["mlp"], F_["average"]
    return fig


# ====================================================================================================== Figure 7
def fig7():
    Q = J("scope")
    I = Q["images"]
    fig = canvas(10.6)
    w, h, gx = 4.00, 3.46, 0.87
    X0, Y = [1.02 + k * (w + gx) for k in range(4)], 5.98
    for k, c in enumerate(I["curves"]):
        a = grid(fig, dict(a=(X0[k], Y, w, h)))["a"]
        layers(a, np.array(c["fine"]), np.array(c["C"]), np.array(c["V"]), c["floor"], np.array(c["power"]), np.array(c["n"]), np.array(c["E"]), np.array(c["T"]), np.array(c["test_error"]), 2000)
        if k == 0:
            a.set_ylabel("Brier score", labelpad=1)
        a.set_xlabel("Training images", labelpad=3)
        tag(fig, X0[k] - (0.92 if k == 0 else 0.52), Y + h + 0.20, "abcd"[k], c["name"])
    legend_row(fig, 10.33)
    A = grid(fig, dict(e=(3.44, 0.98, 5.24, 3.46), f=(10.40, 0.98, 9.16, 3.46)))
    a = A["e"]
    ms = sorted(I["methods"], key=lambda m: I["methods"][m]["mean"])
    a.set_ylim(len(ms) - 0.5, -0.5), a.set_xlim(0, max(max(I["methods"][m]["units"]) for m in ms) * 1.03)
    nm = {"(total-error law)": "Total-error law", "Power law, floor >= 0": "Power law, floor ≥ 0", "Median of 13 families": "Median of 13 families", "Last observed error": "Last observed error"}
    for i, m in enumerate(ms):
        v = I["methods"][m]
        bar(a, 0, v["mean"], i - 0.37, i + 0.37, (MAD3, MAD) if m == "Twins" else ("#DFE8EE", "#7FA3BD"))
        a.scatter(v["units"], np.full(len(v["units"]), i) + np.linspace(-0.2, 0.2, len(v["units"])), s=80, color="white", edgecolors=INK, linewidths=2.2, zorder=5, clip_on=False)
    a.set_yticks(range(len(ms))), a.set_yticklabels([nm.get(m, m) for m in ms], fontsize=FM)
    t = a.get_yticklabels()[ms.index("Twins")]
    t.set_fontweight("bold"), t.set_color(MAD)
    a.tick_params(axis="y", length=0, pad=8), a.spines["left"].set_visible(False)
    a.xaxis.set_major_locator(Loc(6, steps=[1, 2, 5, 10])), plain(a, 1), a.set_xlabel("Forecast error")
    tag(fig, 0.12, 4.64, "e", "Image networks")
    a, Z = A["f"], Q["size"]
    N = [int(k) for k in Z]
    x = np.arange(len(N))
    show = [("Gaussian process", VIR2, "Gaussian process"), ("Last observed error", "#BDB09A", "Last observed error"), ("Power law, floor >= 0", STONE, "Power law, floor ≥ 0"), ("LC-PFN prior", OCH2, "LC-PFN prior"), ("(total-error law)", PRU2, "Total-error law"), ("Twins", MAD, "Twins")]
    ys = {m: np.array([Z[str(k)][m]["mean"] for k in N]) for m, *_ in show}
    a.set_xlim(-0.10, len(N) - 0.90), a.set_ylim(0, 0.50)
    grad_between(a, x, 0 * x, ys["Twins"], (MAD3, MAD3), angle="v", a0=0.0, a1=0.55, z=1)
    for m, c, _ in show:
        us = m == "Twins"
        line(a, x, ys[m], c, lw=6 if us else 4.2, z=7 if us else 5)
        dots(a, x, ys[m], c, s=190 if us else 115, z=8 if us else 6, lw=3.6 if us else 3)
    for part, xx in ((show[:3], 0.20), (show[3:], 0.67)):
        key_lines(a, [(t, c, 6 if m == "Twins" else 4.2, 150 if m == "Twins" else 100, m == "Twins") for m, c, t in part], xx, 0.955, 0.105, 0.07)
    a.set_xticks(x), a.set_xticklabels([f"{k:,}" for k in N]), a.set_yticks([0, 0.1, 0.2, 0.3, 0.4, 0.5]), plain(a, y=1)
    a.set_xlabel("Rows in the sample"), a.set_ylabel("Forecast error")
    tag(fig, 9.22, 4.64, "f", "Other sample sizes")
    return fig


if __name__ == "__main__":
    names = {"2": "fig2_relatives", "3": "fig3_forecasts", "4": "fig4_curves", "5": "fig5_mechanism", "6": "fig6_decisions", "7": "fig7_scope"}
    for k in sys.argv[1:] or list(names):
        fig = globals()["fig" + k]()
        save(fig, names[k])
        plt.close(fig)
