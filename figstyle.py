"""Drawing functions shared by all figures: fonts, colors, gradient fills, lines and labels."""
import glob
import os
import tempfile

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager as fm
from matplotlib import patheffects as pe
from matplotlib.colors import LinearSegmentedColormap, to_rgb
from matplotlib.patches import PathPatch
from matplotlib.path import Path


def truetype(path):
    """TrueType copy of an OpenType font in the temporary folder, so that the PDF files embed a standard font type."""
    from fontTools.pens.cu2quPen import Cu2QuPen
    from fontTools.pens.ttGlyphPen import TTGlyphPen
    from fontTools.ttLib import TTFont, newTable
    out = os.path.join(tempfile.gettempdir(), "twins_fonts", os.path.basename(path)[:-4] + ".ttf")
    if not os.path.exists(out):
        os.makedirs(os.path.dirname(out), exist_ok=True)
        f = TTFont(path)
        names, shapes, glyphs = f.getGlyphOrder(), f.getGlyphSet(), {}
        for g in names:
            pen = TTGlyphPen(shapes)
            shapes[g].draw(Cu2QuPen(pen, 0.5, reverse_direction=True))
            glyphs[g] = pen.glyph()
        f["loca"], f["glyf"] = newTable("loca"), newTable("glyf")
        f["glyf"].glyphOrder, f["glyf"].glyphs = names, glyphs
        for g in names:
            glyphs[g].recalcBounds(f["glyf"])
        f["hmtx"].metrics = {g: (f["hmtx"][g][0], getattr(glyphs[g], "xMin", 0)) for g in names}      # side bearings must equal the outlines
        f["maxp"].tableVersion = 0x00010000
        for k in ("maxZones", "maxTwilightPoints", "maxStorage", "maxFunctionDefs", "maxInstructionDefs", "maxStackElements", "maxSizeOfInstructions", "maxComponentElements"):
            setattr(f["maxp"], k, 1 if k == "maxZones" else 0)
        f["post"].formatType, f["post"].extraNames, f["post"].mapping, f["post"].glyphOrder = 2.0, [], {}, names
        for k in ("CFF ", "VORG", "GPOS", "GSUB", "GDEF"):
            if k in f:
                del f[k]
        f.sfntVersion = "\x00\x01\x00\x00"
        f.save(out + ".part"), os.replace(out + ".part", out)
    return out


for f in [g for d in ("/usr/share/texmf", "/usr/share/texlive/texmf-dist") for g in glob.glob(d + "/fonts/opentype/public/tex-gyre/texgyreheros-*.otf")] + glob.glob(os.path.expanduser("~/.fonts/texgyreheros-*.otf")):
    if "cn-" in f:
        continue
    try:
        fm.fontManager.addfont(truetype(f))
    except Exception:
        fm.fontManager.addfont(f)
if any("texgyreheros" in f.fname and f.fname.endswith(".ttf") for f in fm.fontManager.ttflist):
    fm.fontManager.ttflist = [f for f in fm.fontManager.ttflist if not ("texgyreheros" in f.fname and f.fname.endswith(".otf"))]
HAVE = {f.name for f in fm.fontManager.ttflist}
FONT = next((f for f in ("TeX Gyre Heros", "Helvetica", "Arial", "Liberation Sans", "DejaVu Sans") if f in HAVE), "DejaVu Sans")
W, PRINT = 20.0, 7.09
FS, FM, FL, FT, FP = 23, 24, 25, 27, 32                            # ticks, notes, axis labels, panel titles, panel letters
LW, LW2, LAX = 5.0, 3.6, 1.8                                       # main line, other lines, axes
MS, MS2 = 150, 95                                                  # marker areas

# colors
INK, SUB, LINE, IVORY, PAPER = "#1A1C22", "#5C574E", "#D8D1C1", "#F7F2E6", "#FFFFFF"
PRU, PRU2, PRU3 = "#0A2A4A", "#3A6F9C", "#A9C4D8"                  # Prussian blue
MAD, MAD2, MAD3 = "#7A1420", "#B8443A", "#E6B09C"                  # rose madder
OCH, OCH2, OCH3 = "#A86F14", "#DDB05A", "#F2E0B8"                  # ochre and gold
VIR, VIR2 = "#1D5B4C", "#7FA896"                                   # viridian
STONE, STONE2 = "#8D8576", "#CEC6B5"
LEARN = dict(ridge="#0A2A4A", krr="#5A93BE", rf="#1D5B4C", gbdt="#8C9A3E", knn="#CF9A2E", mlp="#C4613B", tree="#7A1420")
LNAME = dict(tree="Decision tree", mlp="Neural network", knn="Nearest neighbors", gbdt="Gradient boosting", rf="Random forest", krr="Kernel regression", ridge="Linear model")
SHORT = dict(ridge="Linear", krr="Kernel", rf="Forest", gbdt="Boosting", knn="Neighbors", mlp="Network", tree="Tree")
ORDER = ["ridge", "krr", "rf", "gbdt", "knn", "mlp", "tree"]
RELIEF = LinearSegmentedColormap.from_list("relief", ["#0A2A4A", "#2C628F", "#7FA9C4", "#EFE6CF", "#E0B45E", "#BE5A3A", "#7A1420"])
EMBER = LinearSegmentedColormap.from_list("ember", ["#B9CCD9", "#5A8FB8", "#0A2A4A", "#7A1420", "#C4613B", "#F0C46A"])


def setup():
    mpl.rcParams.update({
        "font.family": FONT, "font.size": FM, "axes.titlesize": FT, "axes.labelsize": FL, "xtick.labelsize": FS, "ytick.labelsize": FS,
        "axes.edgecolor": INK, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK, "text.color": INK, "axes.linewidth": LAX,
        "xtick.major.width": LAX, "ytick.major.width": LAX, "xtick.major.size": 7, "ytick.major.size": 7, "xtick.minor.size": 0, "ytick.minor.size": 0,
        "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False, "figure.facecolor": PAPER, "savefig.facecolor": PAPER, "figure.dpi": 100,
        "mathtext.fontset": "custom", "mathtext.rm": FONT, "mathtext.it": FONT + ":italic", "mathtext.bf": FONT + ":bold", "mathtext.fallback": "stixsans",
        "axes.axisbelow": True, "pdf.fonttype": 42, "axes.labelpad": 5})


def cmap(*c):
    return LinearSegmentedColormap.from_list("g", c)


def mix(a, b, t):
    return tuple(np.array(to_rgb(a)) * (1 - t) + np.array(to_rgb(b)) * t)


def canvas(h):
    """A figure of W x h inches; fig._bg is an axes that covers it all, in inches, below everything else."""
    fig = plt.figure(figsize=(W, h))
    ax = fig._bg = fig.add_axes([0, 0, 1, 1], zorder=-10)
    ax.set_xlim(0, W), ax.set_ylim(0, h), ax.axis("off")
    return fig


def grid(fig, boxes):
    """boxes: {name: (x, y, w, h)} in inches from the lower left corner."""
    w, h = fig.get_size_inches()
    return {k: fig.add_axes([b[0] / w, b[1] / h, b[2] / w, b[3] / h]) for k, b in boxes.items()}


def tag(fig, x, y, s, title):
    """Panel letter and title on one baseline, in inches."""
    w, h = fig.get_size_inches()
    fig.text(x / w, y / h, s, fontsize=FP, fontweight="bold", ha="left", va="baseline")
    fig.text((x + 0.42) / w, y / h, title, fontsize=FT, fontweight="bold", ha="left", va="baseline")


def grad_poly(ax, xy, colors, angle="v", alpha=1.0, z=2, ext=None, a0=None, a1=None, n=256):
    """Fill the polygon xy with a linear gradient (v: bottom to top, h: left to right). a0, a1: alpha at both ends."""
    lim = ax.get_xlim(), ax.get_ylim()
    p = PathPatch(xy if isinstance(xy, Path) else Path(np.asarray(xy, float)), fc="none", ec="none", transform=ax.transData)
    ax.add_patch(p)
    v = p.get_path().vertices
    x0, x1, y0, y1 = ext or (v[:, 0].min(), v[:, 0].max(), v[:, 1].min(), v[:, 1].max())
    c = cmap(*colors)(np.linspace(0, 1, n))
    c[:, 3] = alpha if a0 is None else np.linspace(a0, a1, n)
    im = c[:, None] if angle == "v" else c[None]
    if ax.get_xscale() != "linear" or ax.get_yscale() != "linear":
        q = ax.transAxes.inverted().transform(ax.transData.transform([[x0, y0], [x1, y1]]))
        i = ax.imshow(im, extent=(q[0, 0], q[1, 0], q[0, 1], q[1, 1]), transform=ax.transAxes, origin="lower", aspect="auto", zorder=z, interpolation="bilinear")
    else:
        i = ax.imshow(im, extent=(x0, x1, y0, y1), origin="lower", aspect="auto", zorder=z, interpolation="bilinear")
    i.set_clip_path(p)
    ax.set_xlim(lim[0]), ax.set_ylim(lim[1])
    return i


def grad_between(ax, x, lo, hi, colors, **k):
    lo, hi = np.broadcast_to(lo, np.shape(x)), np.broadcast_to(hi, np.shape(x))
    return grad_poly(ax, np.r_[np.c_[x, hi], np.c_[x[::-1], lo[::-1]]], colors, **k)


def bar(ax, x0, x1, y0, y1, colors, angle="h", z=3):
    """Square-ended bar with a gradient along its length and a fine edge."""
    a, b, c, d = min(x0, x1), max(x0, x1), min(y0, y1), max(y0, y1)
    if angle == "h" and x1 < x0 or angle == "v" and y1 < y0:
        colors = colors[::-1]
    r = grad_poly(ax, [(a, c), (b, c), (b, d), (a, d)], colors, angle=angle, z=z)
    return r


def rounded(x, y, w, h, r):
    k = 0.5523 * r
    v = [(x + r, y), (x + w - r, y), (x + w - r + k, y), (x + w, y + r - k), (x + w, y + r), (x + w, y + h - r), (x + w, y + h - r + k), (x + w - r + k, y + h),
         (x + w - r, y + h), (x + r, y + h), (x + r - k, y + h), (x, y + h - r + k), (x, y + h - r), (x, y + r), (x, y + r - k), (x + r - k, y), (x + r, y)]
    L, C = Path.LINETO, Path.CURVE4
    return Path(v, [Path.MOVETO, L, C, C, C, L, C, C, C, L, C, C, C, L, C, C, C])


def line(ax, x, y, color, lw=LW, z=5, case=2.6, **k):
    """Line with a white outline that separates crossing lines."""
    return ax.plot(x, y, color=color, lw=lw, zorder=z, solid_capstyle="round", solid_joinstyle="round", path_effects=[pe.Stroke(linewidth=lw + case, foreground="white"), pe.Normal()], **k)[0]


def dots(ax, x, y, color, s=MS, z=7, face="white", lw=None, **k):
    return ax.scatter(x, y, s=s, color=face, edgecolors=color, linewidths=lw or 0.026 * s ** 0.5 * 10, zorder=z, **k)


def halo(t, w=5):
    t.set_path_effects([pe.Stroke(linewidth=w, foreground="white"), pe.Normal()])
    return t


def spread_labels(a, items, x0, x1, xt, gap, size=FM, lw=2.0, lo=None, hi=None):
    """Direct labels right of an axes. items = [(y at the line end, text, color, bold)]; gap in data units; joined to the line ends by leaders."""
    tr = mpl.transforms.blended_transform_factory(a.transAxes, a.transData)
    b0, b1 = a.get_ylim()
    lo, hi = b0 if lo is None else lo, b1 if hi is None else hi
    items = sorted(items, key=lambda t: t[0])
    p = []
    for y, *_ in items:
        p.append(max(y, p[-1] + gap) if p else max(y, lo))
    if p[-1] > hi:
        p[-1] = hi
        for i in range(len(p) - 2, -1, -1):
            p[i] = min(p[i], p[i + 1] - gap)
    for (y, s, c, b), q in zip(items, p):
        a.plot([x0, x1], [y, q], color=c, lw=lw, clip_on=False, zorder=6, transform=tr, solid_capstyle="round")
        a.text(xt, q, s, color=mix(c, INK, 0.18), fontsize=size, fontweight="bold" if b else "normal", va="center", ha="left", zorder=9, transform=tr)


def key_lines(a, items, x, y, dy, length, size=FM, pad=0.02):
    """Line key inside an axes, axes fractions: items = [(text, color, line width, marker area, bold)]."""
    for i, (s, c, lw, ms, b) in enumerate(items):
        yy = y - i * dy
        a.plot([x, x + length], [yy, yy], color=c, lw=lw, transform=a.transAxes, zorder=9, solid_capstyle="round", clip_on=False)
        if ms:
            a.scatter([x + length / 2], [yy], s=ms, color="white", edgecolors=c, linewidths=3, transform=a.transAxes, zorder=10, clip_on=False)
        a.text(x + length + pad, yy - 0.004, s, transform=a.transAxes, fontsize=size, fontweight="bold" if b else "normal", color=mix(c, INK, 0.18) if b else INK, va="center", ha="left", zorder=10)


def save(fig, name, folder="figures"):
    os.makedirs(folder, exist_ok=True)
    fig.savefig(f"{folder}/{name}.png", dpi=200)
    fig.savefig(f"{folder}/{name}.pdf", dpi=300, metadata={"CreationDate": None})
    check(fig, name)


def check(fig, name):
    """Print the range of printed type sizes and every text that overlaps another one or leaves the canvas."""
    fig.canvas.draw()
    R = fig.canvas.get_renderer()
    B, w, h = [], *fig.canvas.get_width_height()
    for ax in fig.axes:                                              # tick labels outside the axis limits are not drawn
        for q, lim in ((ax.xaxis, sorted(ax.get_xlim())), (ax.yaxis, sorted(ax.get_ylim()))):
            for t in q.get_major_ticks():
                if not lim[0] - 1e-9 <= t.get_loc() <= lim[1] + 1e-9:
                    t.label1.set_visible(False)
    for t in fig.findobj(mpl.text.Text):
        if t.get_visible() and t.get_text().strip():
            b = t.get_window_extent(R)
            if b.width > 1:
                B.append((t, b))
    sizes = sorted({round(t.get_fontsize() * PRINT / W, 1) for t, _ in B})
    out = [t.get_text()[:30] for t, b in B if b.x0 < -1 or b.y0 < -1 or b.x1 > w + 1 or b.y1 > h + 1]
    hit = []
    for i, (t, a) in enumerate(B):
        for u, b in B[i + 1:]:
            ox, oy = min(a.x1, b.x1) - max(a.x0, b.x0), min(a.y1, b.y1) - max(a.y0, b.y0)
            if ox > 2 and oy > 5 and t.get_rotation() == u.get_rotation():
                hit.append((t.get_text()[:26], u.get_text()[:26]))
    print(f"[{name}] texts {len(B)} | printed type {sizes[0]} to {sizes[-1]} pt | overlaps {hit[:10]} | outside {out}")
