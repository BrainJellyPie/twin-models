"""Figure 1: schematic overview of the method."""
from figstyle import *

setup()
H = 10.6
fig = canvas(H)
bg = fig._bg
bg.set_zorder(0)
BODY, FORM, HEAD = 25, 27, 28                                      # labels, formulas, module titles
TA, TB, TH = ("#1D5B4C", "#8FB8A6"), ("#B97C18", "#EBC777"), ("#B9B1A1", "#DDD6C8")      # rows of twin A, rows of twin B, held-out rows
FLOOR, SHARED, PRIV, COPY = (PRU, "#1F4F7C"), ("#7FA6C6", "#BED3E2"), ("#B8443A", "#E2A58F"), ("#DDB05A", "#F0D9A2")


def inner(x, y, w, h, z=5):
    a = fig.add_axes([x / W, y / H, w / W, h / H], zorder=z)
    a.patch.set_alpha(0)
    return a


def card(x, y, w, h):
    P = rounded(x, y, w, h, 0.16)
    grad_poly(bg, P, ("#F6F1E4", "#FFFFFF"), z=1)
    bg.add_patch(PathPatch(P, fc="none", ec="#CFC6B2", lw=1.8, zorder=2))


def disc(cx, cy, r, z, n=140):
    t = np.linspace(0, 2 * np.pi, n)
    return np.c_[cx + r * np.cos(t), cy + r * np.sin(t)]


def head(x, y, k, s):
    """Number and title of a module."""
    grad_poly(bg, disc(x, y, 0.29, 8), (PRU, "#1F4F7C"), z=8)
    bg.plot(*disc(x, y, 0.235, 8).T, color=OCH2, lw=1.6, zorder=9)
    bg.text(x, y - 0.012, str(k), fontsize=BODY, color="white", ha="center", va="center", fontweight="bold", zorder=10)
    bg.text(x + 0.46, y - 0.01, s, fontsize=HEAD, ha="left", va="center", fontweight="bold", zorder=9)


def arrow(x0, y0, x1, y1, color=PRU, w=0.17, hw=0.46, hl=0.27, z=9):
    """Straight solid arrow from one point to another, along an axis of the page."""
    p, q = np.array([x0, y0], float), np.array([x1, y1], float)
    u = (q - p) / np.linalg.norm(q - p)
    m = np.array([-u[1], u[0]])
    b = q - u * hl
    bg.fill(*np.array([p + m * w / 2, b + m * w / 2, b + m * hw / 2, q, b - m * hw / 2, b - m * w / 2, p - m * w / 2]).T, color=color, lw=0, zorder=z)


def medal(cx, cy, r, ring, s):
    """One learner; the color of the ring marks its training rows."""
    grad_poly(bg, disc(cx, cy, r, 6), ring, z=6)
    grad_poly(bg, disc(cx, cy, r * 0.86, 7), ("#14161C", "#3C4150"), z=7)
    L = [(-0.48, [-0.36, 0, 0.36]), (0.0, [-0.54, -0.18, 0.18, 0.54]), (0.48, [-0.20, 0.20])]
    for (xa, ya), (xb, yb) in zip(L[:-1], L[1:]):
        for a in ya:
            for b in yb:
                bg.plot([cx + xa * r, cx + xb * r], [cy + a * r, cy + b * r], color="white", lw=1.5, alpha=0.6, zorder=8)
    for x, ys in L:
        bg.scatter([cx + x * r] * len(ys), [cy + a * r for a in ys], s=80, color="white", zorder=9, lw=0)
    bg.text(cx + r + 0.16, cy, s, fontsize=BODY, fontweight="bold", ha="left", va="center", color=mix(ring[0], INK, 0.15), zorder=9)


def rows(x, y, w, n, h, cols, gap=0.05, seed=0, nc=5):
    """n rows drawn as strips of cells in one color family; y is the top edge."""
    r, cw = np.random.default_rng(seed), w / nc
    for i in range(n):
        for j in range(nc):
            bg.add_patch(plt.Rectangle((x + j * cw, y - (i + 1) * h + gap), cw - gap, h - gap, fc=mix(cols[0], cols[1], r.uniform(0, 1)), ec="none", zorder=6))


# ------------------------------------------------------------------ geometry: cards 3 and 4 have the same width, so every arrow is centred on both of its cards
M, G = 0.08, 0.66
hh = (H - 2 * M - G) / 2
yT, yB = M + hh + G, M
wA, wC = 5.16, 7.62
wB = W - 2 * M - 2 * G - wA - wC
xA, xB, xC = M, M + wA + G, W - M - wC
wE = W - 2 * M - G - wC
xE = M
for x, y, w in ((xA, yT, wA), (xB, yT, wB), (xC, yT, wC), (xC, yB, wC), (xE, yB, wE)):
    card(x, y, w, hh)
hy = hh - 0.50

# ------------------------------------------------------------------ 1 twins
head(xA + 0.50, yT + hy, 1, "Twins trained apart")
x0, y0, rh, sep = xA + 0.24, yT + hh - 0.98, 0.255, 0.12
rows(x0, y0, 1.66, 5, rh, TA, seed=1)
rows(x0, y0 - 5 * rh - sep, 1.66, 5, rh, TB, seed=2)
rows(x0, y0 - 10 * rh - 2 * sep, 1.66, 2, rh, TH, seed=3)
yA, yB_, cx = y0 - 2.5 * rh + 0.025, y0 - 7.5 * rh - sep + 0.025, xA + 3.13
for yy, c, s in ((yA, TA, "Twin A"), (yB_, TB, "Twin B")):
    arrow(x0 + 1.72, yy, cx - 0.66, yy, color=mix(c[0], c[1], 0.12), w=0.12, hw=0.32, hl=0.21)
    medal(cx, yy, 0.60, c, s)
bg.text(x0 + 1.76, y0 - 11 * rh - 2 * sep + 0.025, "Held-out rows", fontsize=BODY, color=SUB, ha="left", va="center", zorder=9)
bg.text(xA + wA / 2, yT + 0.33, "One algorithm, separate rows", fontsize=BODY, ha="center", va="center", zorder=9)

# ------------------------------------------------------------------ 2 split of the error
head(xB + 0.50, yT + hy, 2, "Two parts of the error")
a = inner(xB + 0.24, yT + 1.36, wB - 0.48, hh - 2.28)
x = np.linspace(0, 1, 500)
y = 0.50 + 0.34 * np.sin(5.6 * x + 0.3) + 0.08 * np.sin(13 * x)
mid = y - 0.40 * np.exp(-((x - 0.31) / 0.13) ** 2) + 0.40 * np.exp(-((x - 0.74) / 0.13) ** 2) - 0.03
dv = 0.045 + 0.085 * np.sin(8.5 * x + 1.0) ** 2
fA, fB = mid + dv, mid - dv
a.set_xlim(0, 1), a.set_ylim(0.0, 1.02), a.axis("off")
grad_between(a, x, np.minimum(y, mid), np.maximum(y, mid), SHARED[::-1], z=2)
grad_between(a, x, fB, fA, PRIV, z=3)
line(a, x, fA, TA[0], lw=4.4, z=6), line(a, x, fB, "#C08A24", lw=4.4, z=6)
line(a, x, y, INK, lw=6, z=7, case=3.4)
a.text(0.515, 0.90, "Truth", fontsize=BODY, fontweight="bold", va="center", ha="right", zorder=9)
for s, xx, c in (("Twin A", 0.758, TA[0]), ("Twin B", 1.0, "#9A6710")):
    a.text(xx, 0.90, s, color=c, fontsize=BODY, fontweight="bold", va="center", ha="right", zorder=9)
for k, (c, s, f) in enumerate(((SHARED, "Shared", r"$C=\mathrm{E}\,(y-f_A)(y-f_B)$"), (PRIV, "Private", r"$V=\frac{1}{2}\,\mathrm{E}\,(f_A-f_B)^2$"))):
    yy = yT + 1.02 - 0.64 * k
    grad_poly(bg, rounded(xB + 0.26, yy - 0.15, 0.34, 0.30, 0.04), c, angle="h", z=9)
    bg.text(xB + 0.72, yy, s, fontsize=BODY, fontweight="bold", va="center", zorder=9)
    bg.text(xB + wB - 0.22, yy, f, fontsize=BODY + 1, va="center", ha="right", zorder=9)

# ------------------------------------------------------------------ 3 kinship
head(xC + 0.50, yT + hy, 3, "Kinship correction")
sx, sw, bh = xC + 0.26, 3.30, 0.56
y1, y2 = yT + 2.74, yT + 1.86
e0, e1 = sx + 0.32 * sw, sx + 0.68 * sw
rect = lambda u, v, yy, hgt: [(u, yy), (v, yy), (v, yy + hgt), (u, yy + hgt)]
for yy in (y1, y2):
    grad_poly(bg, rect(sx, sx + sw, yy, bh), ("#E9E3D4", "#E9E3D4"), z=5)
grad_poly(bg, rect(sx, e0, y1, bh), (TA[0], TA[1]), angle="h", z=6), grad_poly(bg, rect(e1, sx + sw, y2, bh), (TB[1], TB[0]), angle="h", z=6)
for yy in (y1, y2):
    grad_poly(bg, rect(e0, e1, yy, bh), (TA[1], TB[1]), angle="h", z=7)
grad_poly(bg, rect(e0, e1, y2 + bh, y1 - y2 - bh), (TA[1], TB[1]), angle="h", alpha=0.35, z=4)
for u in (e0, e1):
    bg.plot([u, u], [y2, y1 + bh + 0.10], color=INK, lw=2, ls=(0, (3, 2)), zorder=8)
bg.text(sx + sw / 2, y1 + bh + 0.32, r"Shared fraction $r$", fontsize=BODY, ha="center", va="center", zorder=9)
bg.text(sx + sw / 2, yT + 1.36, "Model difference", fontsize=BODY, ha="center", va="center", zorder=9)
bg.text(sx + sw / 2, yT + 0.66, r"$D(r)=V_0+\sum_k(1-w_k)\,V_k$", fontsize=FORM, ha="center", va="center", zorder=9)
px = xC + 4.42
k_ = inner(px, yT + 0.62, wC - 4.42 - 0.30, hh - 1.76)
r = np.linspace(0, 1, 300)
k_.set_xlim(0, 1), k_.set_ylim(0, 1.03)
grad_between(k_, r, 1 - r, np.ones_like(r), ("#F9EBE4", "#EFC9BB"), angle="h", z=1)
for p, c in ((1.35, "#DD9A84"), (3.0, "#B8443A"), (8.0, MAD)):
    line(k_, r, 1 - r ** p, c, lw=5, z=4)
for v in (1 - r, 0 * r + 1):
    k_.plot(r, v, color=INK, lw=2.6, ls=(0, (4, 2.4)), zorder=5)
k_.text(0.05, 0.11, r"$(1-r)V$", fontsize=BODY + 1, ha="left", va="center")
k_.text(1.0, 1.045, r"$V$", fontsize=FORM, ha="right", va="bottom")
k_.set_xticks([0, 1]), k_.set_xticklabels(["0", "1"], fontsize=BODY), k_.set_yticks([])
k_.set_xlabel(r"$r$", fontsize=FORM, labelpad=-26), k_.set_ylabel(r"$D(r)$", fontsize=FORM, labelpad=6)

# ------------------------------------------------------------------ 4 two laws
xD, wD = xC, wC
head(xD + 0.50, yB + hy, 4, "Laws for the two parts")
n = np.linspace(1, 9, 300)
gp = 0.34
pw, ph = (wD - 0.52 - gp) / 2, hh - 2.52
for k in range(2):
    a = inner(xD + 0.26 + k * (pw + gp), yB + 1.46, pw, ph)
    a.set_xlim(1, 9), a.set_ylim(0, 1.03), a.set_xticks([]), a.set_yticks([])
    if k == 0:
        c = 0.36 + 0.60 * n ** -0.75
        grad_between(a, n, 0 * n, 0 * n + 0.36, FLOOR, z=2), grad_between(a, n, 0 * n + 0.36, c, SHARED, z=2)
        a.plot(n, 0 * n + 0.36, color="white", lw=2, zorder=3)
        line(a, n, c, PRU2, z=5)
        a.text(5.0, 0.175, "Floor", color="white", fontsize=BODY, fontweight="bold", ha="center", va="center", zorder=9)
        a.text(8.9, 0.90, "Shared", color=PRU2, fontsize=BODY, fontweight="bold", ha="right", va="center")
    else:
        v1, v2 = 0.95 / n, 0.95 * (0.55 + 0.45 * n ** -0.75)
        grad_between(a, n, v1, v2, COPY, z=1), grad_between(a, n, 0 * n, v1, PRIV, z=2)
        line(a, n, v1, "#B8443A", z=5), line(a, n, v2, "#B97C18", z=5)
        a.text(8.9, 0.90, "Private", color="#A33A31", fontsize=BODY, fontweight="bold", ha="right", va="center")
        a.text(5.7, 0.405, "Copying", fontsize=BODY, fontweight="bold", ha="center", va="center", zorder=9)
        a.text(3.05, 0.085, "Averaging", color="white", fontsize=BODY, fontweight="bold", ha="center", va="center", zorder=9)
    a.set_xlabel(r"Training rows $n$", fontsize=BODY, labelpad=6)
for k, f in enumerate((r"$C(n)=c+b\,n^{-\beta}$", r"$V(n)=\frac{v}{n}$  or  $\rho\,C(n)$")):
    bg.text(xD + 0.26 + k * (pw + gp) + pw / 2, yB + 0.50, f, fontsize=FORM + 1, ha="center", va="center", zorder=9)

# ------------------------------------------------------------------ 5 forecast
head(xE + 0.50, yB + hy, 5, "Forecast of the total error")
pE = 7.30
a = inner(xE + 0.26, yB + 0.62, pE, hh - 1.54)
f_ = lambda q: (0.17 + 0.22 * 10 ** (-0.42 * 1.9 * q), 0.60 * 10 ** (-0.36 * 1.9 * q))       # schematic shared and private parts along a log axis
n, p0 = np.linspace(0, 1, 400), 0.38
C, V = f_(n)
fl = 0.17 + 0 * n
a.set_xlim(0, 1), a.set_ylim(0, 1.02), a.set_xticks([]), a.set_yticks([])
grad_between(a, n, 0 * n, fl, FLOOR, z=2), grad_between(a, n, fl, C, SHARED, z=2), grad_between(a, n, C, C + V, PRIV, z=2)
for v in (fl, C):
    a.plot(n, v, color="white", lw=2, zorder=3)
q = n >= p0
line(a, n, C + V, INK, lw=6, z=6, case=3.4)
for K in (2, 4):
    a.plot(n[q], (C + V / K)[q], color=INK, lw=3.6, ls=(0, (2.4, 1.5)), zorder=5, path_effects=[pe.Stroke(linewidth=6.4, foreground="white"), pe.Normal()])
for yy, ls, lw, t_ in ((0.80, "-", 6, "One model"), (0.665, (0, (2.4, 1.5)), 3.6, r"Average of $K$")):
    a.plot([0.555, 0.64], [yy, yy], color=INK, lw=lw, ls=ls, zorder=8)
    a.text(0.66, yy - 0.004, t_, fontsize=BODY, ha="left", va="center", zorder=9)
u = np.linspace(0.02, p0, 7)
a.scatter(u, np.interp(u, n, C + V), s=190, color="white", edgecolors=INK, linewidths=3.6, zorder=8)
top = (C + V)[np.searchsorted(n, p0)]
a.plot([p0, p0], [0, top], color="white", lw=2.6, ls=(0, (3, 2)), zorder=4), a.plot([p0, p0], [top, 1.0], color=INK, lw=2.2, ls=(0, (3, 2)), zorder=4)
for s, dx, ha in (("Sample", -0.02, "right"), ("Forecast", 0.02, "left")):
    a.text(p0 + dx, 0.955, s, fontsize=BODY, ha=ha, va="center", fontweight="bold", zorder=9)
for s, yy, c in (("Floor", 0.082, "white"), ("Shared", 0.248, INK), ("Private", 0.46, "white")):
    a.text(0.19, yy, s, color=c, fontsize=BODY, ha="center", va="center", fontweight="bold", zorder=9)
bg.text(xE + 0.26 + pE / 2, yB + 0.32, r"Training rows $n$ (log scale)", fontsize=BODY, ha="center", va="center", zorder=9)
ox, ow = xE + 0.26 + pE + 0.42, wE - pE - 0.26 - 0.42 - 0.28
bg.text(ox + ow / 2, yB + hh - 0.86, r"$C(n)+\frac{V(n)}{K}$", fontsize=36, ha="center", va="center", zorder=9)
(C0, V0), (C1, V1) = f_(p0), f_(1.0)
for k, (s, c, v) in enumerate((("At the sample size", C0, V0), ("More rows", C1, V1), ("Average of models", C0, V0 / 4), ("Both", C1, V1 / 4))):
    yy, u, e = yB + 2.60 - 0.79 * k, ow / (C0 + V0), 0.17
    for lo, hi, col in ((0, e, FLOOR), (e, c, SHARED), (c, c + v, PRIV)):
        grad_poly(bg, rect(ox + lo * u, ox + hi * u, yy, 0.30), col, angle="v", z=5)
    for m in (e, c):
        bg.plot([ox + m * u] * 2, [yy, yy + 0.30], color="white", lw=2, zorder=6)
    bg.text(ox, yy + 0.475, s, fontsize=BODY, ha="left", va="center", zorder=9)

# ------------------------------------------------------------------ flow: straight arrows inside the gaps
ga = 0.09
ym = yT + hh / 2
arrow(xA + wA + ga, ym, xB - ga, ym), arrow(xB + wB + ga, ym, xC - ga, ym)
arrow(xC + wC / 2, yT - ga, xC + wC / 2, yB + hh + ga)
arrow(xC - ga, yB + hh / 2, xE + wE + ga, yB + hh / 2)
bg.set_xlim(0, W), bg.set_ylim(0, H)

save(fig, "fig1_method")
