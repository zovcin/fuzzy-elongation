#!/usr/bin/env python3
# -----------------------------------------------------------------------------
# demo02.py -- step by step: how the "_MBRs" figures of the paper are made
#              (test/<image>_MBRs.png, made in one go by r2_figures.py).
#
# The figure draws three kinds of rectangles on a grey-level image:
#   red, solid    : the mean MBR. Its sides are the mean long side l and the mean
#                   short side s of the minimum-area bounding rectangles (MBRs)
#                   of all alpha-cuts. Its centre is the mean centre of these
#                   rectangles, and its direction is the circular mean of their
#                   long sides. Its aspect ratio is E_MBR = l / s (Definition 3).
#   green, dashed : the projection rectangle, with sides w_a and w_b at the
#                   maximising angle theta, drawn at the centre of the red one.
#                   Its aspect ratio is E (Definition 1).
#   orange, dotted: two rectangles with aspect ratio E~_MBR, the mean of the
#                   ratios of the cut MBRs (Remark 2). Same centre and direction
#                   as the red one. One has sides E~ * s and s, the other l and l / E~.
#
# Which image
#   * Default: the MRI slice, test/mri_scan.png.
#   * Command line: python demo02.py ../test/l14nr001.tif
#   * VSCode cells or debugger: change IMAGE in Step 0.
#   For the six images of Table 1 the paper's values are printed next to the
#   results. Any other grey-level image works too, without that comparison.
#
# How to use it in VSCode
#   * Interactive: open this file and click "Run Cell" above any "# %%" line,
#     or press Shift+Enter in a cell. The variables stay in the Interactive
#     Window and the plots are shown inline. Run the cells in order.
#   * Debugger: set breakpoints and press F5 ("Python Debugger: Current File").
#     Each step then shows its figure in a window. Close the window to go on.
#     Set DEMO_SHOW=0 (or SHOW = False) to skip the windows. The figures are
#     still saved.
#
# Every figure is saved to review02/out/demo02/<image name>/. The figures of
# the paper in test/ are never overwritten.
#
# The functions for the widths and the convex hulls come from demo01.py. Keep
# demo01.py in the same folder. Step into them with F11 in the debugger.
# -----------------------------------------------------------------------------

# %% Step 0: settings and imports
import os
import sys
import time

import numpy as np
import matplotlib

SHOW = os.environ.get("DEMO_SHOW", "1") == "1"      # False: save the figures, do not show them
if not SHOW:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from PIL import Image
import cv2

HERE = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else os.getcwd()
sys.path.insert(0, HERE)
from demo01 import (to_levels, FootprintProjector, adaptive_search, merge_peaks,  # noqa: E402
                    hull_points_of_mask, _circmean)

ROOT = os.path.dirname(HERE)

# The image to analyse. Change it here, or give it on the command line.
IMAGE = os.path.join(ROOT, "test", "mri_scan.png")
_args = [a for a in sys.argv[1:] if not a.startswith("-") and os.path.isfile(a)]
if _args:                                    # in the Interactive Window sys.argv holds kernel options
    IMAGE = os.path.abspath(_args[0])

NAME = os.path.splitext(os.path.basename(IMAGE))[0]
OUT = os.path.join(HERE, "out", "demo02", NAME)
os.makedirs(OUT, exist_ok=True)

# The paper's values for the six images of Table 1 (elongations) and Table 2
# (long axes in degrees). None: the paper reports no direction.
PAPER = {
    "exp_ell_bw":               dict(E=1.4972, n_near=1, E_MBR=1.4949, E_t=1.4904, R=0.99, comp=1,
                                     axis_E=29.7, axis_MBR=28.1),
    "fuzzy_rectangle":          dict(E=1.4944, n_near=1, E_MBR=1.4944, E_t=1.4942, R=1.00, comp=1,
                                     axis_E=60.0, axis_MBR=60.0),
    "l14nr001":                 dict(E=1.3935, n_near=1, E_MBR=1.3684, E_t=1.3710, R=0.75, comp=13237,
                                     axis_E=93.5, axis_MBR=90.3),
    "fuzzy_hexagon_bw":         dict(E=1.3180, n_near=1, E_MBR=1.0022, E_t=1.0022, R=1.00, comp=1,
                                     axis_E=30.2, axis_MBR=None),
    "double_fuzzy_hexagon_bw":  dict(E=1.2599, n_near=2, E_MBR=1.1141, E_t=1.1141, R=1.00, comp=1,
                                     axis_E="158.4 or 21.6", axis_MBR=0.0),
    "mri_scan":                 dict(E=1.1846, n_near=1, E_MBR=1.2494, E_t=5.5903, R=0.29, comp=395,
                                     axis_E=82.1, axis_MBR=None),
}
REF = PAPER.get(NAME)


def paper(key, fmt="{:.4f}"):
    """'(paper: value)' for the images of Table 1, else an empty string."""
    if REF is None:
        return ""
    v = REF[key]
    return "(paper: ---)" if v is None else f"(paper: {v if isinstance(v, str) else fmt.format(v)})"


def axis(a):
    """An axis angle in degrees mod 180, rounded to 0.1 (179.96 prints as 0.0)."""
    return f"{round(a % 180, 1) % 180:.1f}°"


def show(fig, name):
    """Save the figure to OUT/<name>.png and show it if SHOW is set."""
    path = os.path.join(OUT, name + ".png")
    fig.savefig(path, dpi=100)
    print(f"    figure: {path}")
    if SHOW:
        plt.show()
    plt.close(fig)


print(f"Step 0: image {IMAGE}")
print(f"    figures go to {OUT}")
print("    the paper's values are shown" if REF else "    not an image of Table 1: no paper values")


# %% Step 1: read the image as grey levels
# load_mu() of demo01.py does steps 1 and 2 in one call. Here they are split up.
raw = np.array(Image.open(IMAGE).convert("L"), dtype=np.float64) / 255.0
H, W = raw.shape
print(f"Step 1: {W} x {H} pixels, grey values {raw.min():.3f} .. {raw.max():.3f}")

fig, ax = plt.subplots(figsize=(6, 6 * H / W))
ax.imshow(raw, cmap="gray", vmin=0, vmax=1)
ax.set_title("Step 1: the image, grey / 255")
show(fig, "step1_raw")


# %% Step 2: membership mu = g / 255, inverted if the border is bright
# The object must have large membership. A dark object on white paper is
# therefore inverted. The test is the mean of a 10-pixel frame.
b = 10
border = np.concatenate([raw[:b].ravel(), raw[-b:].ravel(), raw[b:-b, :b].ravel(), raw[b:-b, -b:].ravel()])
inverted = border.mean() > 0.5
mu = 1.0 - raw if inverted else raw.copy()
levels = to_levels(mu)                       # integer grey levels 0..255
m = levels.astype(np.float64) / 255.0        # the membership actually used
height = int(levels.max())
print(f"Step 2: border mean {border.mean():.3f} -> inverted: {inverted}")
print(f"    {np.count_nonzero(levels)} pixels with mu > 0, height (largest level) = {height}")

fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.5))
a1.imshow(levels, cmap="gray", vmin=0, vmax=255)
a1.set_title("Step 2: grey levels g, mu = g/255")
hist = np.bincount(levels.ravel(), minlength=256)
a2.bar(np.arange(1, 256), hist[1:], width=1.0)
a2.set_yscale("log")
a2.set_xlabel("grey level g (alpha = g/255)")
a2.set_ylabel("number of pixels")
a2.set_title("histogram (g = 0 left out)")
show(fig, "step2_levels")


# %% Step 3: a few alpha-cuts, their convex hulls and connected components
# The alpha-cut k is the set {g >= k}. Its MBR depends only on the convex hull
# of the pixel centres (plus half a pixel on each side).
# Comp. in Table 1 is the largest number of 8-connected components over 16
# evenly spaced cuts.
comp_k = sorted(set(np.linspace(1, height, 16).astype(int)))
comp = max(cv2.connectedComponents((levels >= k).astype(np.uint8), connectivity=8)[0] - 1 for k in comp_k)
print(f"Step 3: largest number of components over 16 cuts: {comp} {paper('comp', '{}')}")

show_k = sorted(set(np.linspace(1, height, 8).round().astype(int)))    # 8 cuts from the lowest to the core
fig, axes = plt.subplots(2, 4, figsize=(14, 7.5))
for ax, k in zip(axes.ravel(), show_k):
    cut = levels >= k
    n_comp = cv2.connectedComponents(cut.astype(np.uint8), connectivity=8)[0] - 1
    hull = hull_points_of_mask(cut)
    ax.imshow(cut, cmap="gray")
    hp = np.vstack([hull, hull[:1]])
    ax.plot(hp[:, 0], hp[:, 1], color="cyan", lw=1)
    ax.set_title(f"k = {k}: {cut.sum()} px, {n_comp} comp.")
    ax.axis("off")
    print(f"    cut k = {k:3d}: {cut.sum():8d} pixels, {n_comp:5d} components, hull with {len(hull)} vertices")
fig.suptitle("Step 3: alpha-cuts {g >= k} (white) and their convex hulls (cyan)")
show(fig, "step3_cuts")


# %% Step 4: the MBR of every alpha-cut
# Freeman and Shapira: a minimum-area rectangle has a side along an edge of the
# convex hull. Every pixel is a unit square, so in direction u each rectangle
# side grows by |u_x| + |u_y| (the width of one pixel square along u).
# Ties: among areas within tie_tol of the minimum, take the largest aspect ratio.

def cut_mbr(hull, tie_tol=1e-6):
    """MBR of the union of the pixel squares whose centres have convex hull `hull`.
    Returns long side, short side, centre (x, y) and the angle of the long side (degrees)."""
    dirs = [np.array([1.0, 0.0]), np.array([0.0, 1.0])]
    if len(hull) >= 2:
        e = np.roll(hull, -1, axis=0) - hull if len(hull) > 2 else hull[1:] - hull[:1]
        ln = np.hypot(e[:, 0], e[:, 1])
        dirs.extend(list(e[ln > 0] / ln[ln > 0, None]))
    U = np.array(dirs)                               # candidate directions u
    V = np.column_stack([-U[:, 1], U[:, 0]])         # and the orthogonal v
    pu, pv = hull @ U.T, hull @ V.T                  # hull projected on u and v
    h = np.abs(U[:, 0]) + np.abs(U[:, 1])
    eu = pu.max(0) - pu.min(0) + h                   # side along u
    ev = pv.max(0) - pv.min(0) + h                   # side along v
    area, ratio = eu * ev, np.maximum(eu, ev) / np.minimum(eu, ev)
    cand = np.flatnonzero(area <= area.min() * (1 + tie_tol))
    i = int(cand[np.argmax(ratio[cand])])
    centre = 0.5 * (pu[:, i].max() + pu[:, i].min()) * U[i] + 0.5 * (pv[:, i].max() + pv[:, i].min()) * V[i]
    d = U[i] if eu[i] >= ev[i] else V[i]
    return max(eu[i], ev[i]), min(eu[i], ev[i]), centre, float(np.degrees(np.arctan2(d[1], d[0])) % 180)


t0 = time.perf_counter()
ks = np.arange(1, height + 1)
L, S, C, A, NPIX = [], [], [], [], []
for k in ks:
    cut = levels >= k
    l_k, s_k, c_k, a_k = cut_mbr(hull_points_of_mask(cut))
    L.append(l_k); S.append(s_k); C.append(c_k); A.append(a_k); NPIX.append(int(cut.sum()))
L, S, C, A, NPIX = np.array(L), np.array(S), np.array(C), np.array(A), np.array(NPIX)
ratio_k = L / S
top = np.argsort(ratio_k)[::-1][:5] + 1           # the 5 cuts with the largest aspect ratio
print(f"Step 4: MBRs of {len(ks)} cuts in {time.perf_counter() - t0:.2f} s")
print("    every 25th cut, the 5 cuts with the largest aspect ratio (*) and the core:")
print(f"    {'k':>5s} {'pixels':>8s} {'long':>8s} {'short':>8s} {'ratio':>8s} {'angle':>7s}")
for k in sorted(set(range(1, height + 1, 25)) | set(top.tolist()) | {height}):
    i = k - 1
    mark = "*" if k in top else " "
    print(f"   {mark}{k:5d} {NPIX[i]:8d} {L[i]:8.1f} {S[i]:8.1f} {ratio_k[i]:8.2f} {A[i]:6.1f}°")

fig, (a1, a2, a3) = plt.subplots(3, 1, figsize=(9, 9), sharex=True)
a1.plot(ks, L, label="long side l_k")
a1.plot(ks, S, label="short side s_k")
a1.set_ylabel("pixels")
a1.legend()
a2.semilogy(ks, ratio_k, color="C3")
a2.set_ylabel("aspect ratio l_k / s_k")
a3.plot(ks, A, ".", ms=3, color="C2")
a3.set_ylabel("long-side angle (°)")
a3.set_xlabel("alpha-cut k (grey level)")
fig.suptitle("Step 4: MBR of every alpha-cut")
show(fig, "step4_cut_mbrs")


# %% Step 5: aggregate the cut MBRs into the mean MBR
# E_MBR is the ratio of the sums (Definition 3), E~_MBR the mean of the ratios
# (Remark 2). The direction is the circular mean of the long sides (period
# 180°), and R in [0, 1] says how well the cut directions agree.
# The paper reports the direction only if E_MBR >= 1.01 and R >= 0.5.
l_mean, s_mean = L.mean(), S.mean()
centre = C.mean(axis=0)
ang_mean, R = _circmean(A)
E_MBR = L.sum() / S.sum()                   # = l_mean / s_mean
E_tilde = ratio_k.mean()
has_dir = E_MBR >= 1.01 and R >= 0.5
print("Step 5: mean MBR")
print(f"    l = {l_mean:.1f}, s = {s_mean:.1f}, centre = ({centre[0]:.1f}, {centre[1]:.1f})")
print(f"    E_MBR  = sum(l) / sum(s) = {E_MBR:.4f}   {paper('E_MBR')}")
print(f"    E~_MBR = mean(l / s)     = {E_tilde:.4f}   {paper('E_t')}")
print(f"    R = {R:.2f} {paper('R', '{:.2f}')}, direction = "
      + (axis(ang_mean) if has_dir else f"--- ({axis(ang_mean)} not reported)") + f"   {paper('axis_MBR', '{:.1f}°')}")

# Thin cuts: an aspect ratio far above the typical one raises E~_MBR but hardly
# changes E_MBR. Here "far above" means more than 10 times the median ratio.
thin = ratio_k > 10 * np.median(ratio_k)
if thin.any():
    kt = ks[thin]
    print(f"    {thin.sum()} thin cuts (ratio > 10 x median), k = {kt.min()}..{kt.max()}: "
          f"ratios {ratio_k[thin].min():.0f} .. {ratio_k[thin].max():.0f}")
    print(f"    E~_MBR without them = {ratio_k[~thin].mean():.3f}" + ("   (paper: 1.358)" if NAME == "mri_scan" else ""))
else:
    print("    no thin cuts (no ratio above 10 x median)")

# Step 5b: zoom in on the cut with the largest aspect ratio
k_thin = int(top[0])
cut = levels >= k_thin
ys, xs = np.nonzero(cut)
pad = max(40, int(0.05 * max(H, W)))
fig, ax = plt.subplots(figsize=(7, 7))
ax.imshow(levels, cmap="gray", vmin=0, vmax=255)
if cut.sum() < 5000:
    ax.plot(xs, ys, "r.", ms=6)
else:
    ax.contour(cut, levels=[0.5], colors="red", linewidths=1)
ax.set_xlim(xs.min() - pad, xs.max() + pad)
ax.set_ylim(ys.max() + pad, ys.min() - pad)
ax.set_title(f"Step 5b: the cut with the largest ratio, k = {k_thin}: {cut.sum()} pixels,\n"
             f"MBR {L[k_thin - 1]:.1f} x {S[k_thin - 1]:.1f}, ratio {ratio_k[k_thin - 1]:.2f}")
show(fig, "step5b_largest_ratio_cut")


# %% Step 6: the projection-based elongation E
# r(theta) = w_b / w_a, where w_a and w_b are the exact widths of the fuzzy set
# (pixel squares) along a(theta) and b(theta) (Lemma 1). The hybrid search
# refines every local maximum of a grid and doubles the grid until it stops
# improving.
t0 = time.perf_counter()
proj = FootprintProjector(m)
print(f"Step 6: {np.count_nonzero(m)} pixels, {len(proj.M)} kept after the exact pruning")
peaks = adaptive_search(proj)
best = merge_peaks(peaks)
E_hat, theta = best[0]
n_near = sum(1 for v, _ in best if v >= 0.99 * E_hat)
wa, wb = proj.widths(theta)
theta_deg = float(np.degrees(theta))
print(f"    search: {proj.n_eval} evaluations, {time.perf_counter() - t0:.2f} s")
print(f"    E = {E_hat:.4f} {paper('E')}, n_near = {n_near} {paper('n_near', '{}')}")
print(f"    theta = {theta_deg:.1f}°, w_a = {wa:.1f}, w_b = {wb:.1f}")
print(f"    long axis theta + 90° = {axis(theta_deg + 90)}   {paper('axis_E', '{:.1f}°')}")
print("    largest local maxima:", ", ".join(f"{v:.4f} at {np.degrees(t):.1f}°" for v, t in best[:4]))

# r(theta) on a 1° grid, only for the plot
grid = np.radians(np.arange(0, 180, 1.0))
r_grid = np.array([proj.r(t) for t in grid])
fig, ax = plt.subplots(figsize=(9, 4))
ax.plot(np.degrees(grid), r_grid, label="r(theta) on a 1° grid")
ax.plot([np.degrees(t) for _, t in best], [v for v, _ in best], "o", label="refined local maxima")
ax.axhline(0.99 * E_hat, color="gray", ls=":", label="99 % of the maximum (n_near)")
ax.set_xlabel("theta (°)")
ax.set_ylabel("w_b / w_a")
ax.legend()
ax.set_title(f"Step 6: E = {E_hat:.4f} at theta = {theta_deg:.1f}°")
show(fig, "step6_r_theta")


# %% Step 7: draw the figure (as r2_figures.py does)

def corners(c, len0, len1, ang):
    """Closed corner list of a rectangle with centre c, side len0 along angle
    ang (degrees, image coordinates) and side len1 orthogonal to it."""
    a = np.radians(ang)
    u, v = np.array([np.cos(a), np.sin(a)]), np.array([-np.sin(a), np.cos(a)])
    return np.array([c + s0 * len0 / 2 * u + s1 * len1 / 2 * v
                     for s0, s1 in ((1, 1), (-1, 1), (-1, -1), (1, -1), (1, 1))])


fig = plt.figure(figsize=(6, 6 * H / W))
ax = fig.add_axes([0, 0, 1, 1])
ax.imshow(levels, cmap="gray", vmin=0, vmax=255, interpolation="nearest")
lw = 2.5
for P in (corners(centre, E_tilde * s_mean, s_mean, ang_mean), corners(centre, l_mean, l_mean / E_tilde, ang_mean)):
    ax.plot(P[:, 0], P[:, 1], color="orange", lw=lw, ls=":", zorder=2)
P = corners(centre, l_mean, s_mean, ang_mean)
ax.plot(P[:, 0], P[:, 1], color="red", lw=lw, ls="-", zorder=3)
P = corners(centre, wa, wb, theta_deg)        # w_a along a(theta), w_b along b(theta)
ax.plot(P[:, 0], P[:, 1], color="lime", lw=lw, ls="--", zorder=4)
ax.set_xlim(-0.5, W - 0.5)
ax.set_ylim(H - 0.5, -0.5)
ax.axis("off")
handles = [Line2D([], [], color="red", lw=lw, ls="-", label=r"mean MBR, $\hat{\cal E}_{MBR}$"),
           Line2D([], [], color="lime", lw=lw, ls="--", label=r"$w_{\mathbf{a}},w_{\mathbf{b}}$ at $\hat\theta$, $\hat{\cal E}$"),
           Line2D([], [], color="orange", lw=lw, ls=":", label=r"aspect ratio $\widetilde{\cal E}_{MBR}$")]
ax.legend(handles=handles, loc="lower right", fontsize=11, framealpha=0.9)
final = os.path.join(OUT, NAME + "_MBRs.png")
fig.savefig(final, dpi=150)                   # same size and dpi as r2_figures.py
print(f"Step 7: {final}")
if SHOW:
    plt.show()
plt.close(fig)

# %%
