# r2_figures.py -- Figures 1 and 2 of Section 2 (pixel-footprint model).
#   red, solid    : mean MBR (sides = mean long and mean short side of the alpha-cut MBRs,
#                   centre = mean centre, direction = circular mean of the long sides)
#   green, dashed : projection rectangle, sides w_a and w_b at the maximising angle, same centre
#   orange, dotted: the two rectangles with aspect ratio E~_MBR (same centre and direction as red)
# Output: ../test/<name>_MBRs.png
import os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from r2_core import *
from r2_core import _rect_candidates, _circmean

IMAGES = ["exp_ell_bw.png", "fuzzy_rectangle.png", "fuzzy_hexagon_bw.png", "mri_scan.png"]


def mean_mbr(levels, tie_tol=1e-6):
    L, S, A, C = [], [], [], []
    for k in range(1, int(levels.max()) + 1):
        hull = hull_points_of_mask(levels >= k).astype(np.float64)
        U, V = _rect_candidates(hull)
        pu, pv = hull @ U.T, hull @ V.T
        h = np.abs(U[:, 0]) + np.abs(U[:, 1])
        eu = pu.max(0) - pu.min(0) + h
        ev = pv.max(0) - pv.min(0) + h
        area, ratio = eu * ev, np.maximum(eu, ev) / np.minimum(eu, ev)
        cand = np.flatnonzero(area <= area.min() * (1 + tie_tol))
        i = int(cand[np.argmax(ratio[cand])])
        c = 0.5 * (pu[:, i].max() + pu[:, i].min()) * U[i] + 0.5 * (pv[:, i].max() + pv[:, i].min()) * V[i]
        d = U[i] if eu[i] >= ev[i] else V[i]
        L.append(max(eu[i], ev[i])); S.append(min(eu[i], ev[i])); C.append(c)
        A.append(np.degrees(np.arctan2(d[1], d[0])) % 180)
    L, S, C = np.array(L), np.array(S), np.array(C)
    ang, R = _circmean(A)
    return C.mean(0), L.mean(), S.mean(), ang, float((L / S).mean())


def corners(c, len0, len1, ang):
    a = np.radians(ang)
    u, v = np.array([np.cos(a), np.sin(a)]), np.array([-np.sin(a), np.cos(a)])
    P = [c + s0 * len0 / 2 * u + s1 * len1 / 2 * v for s0, s1 in ((1, 1), (-1, 1), (-1, -1), (1, -1), (1, 1))]
    return np.array(P)


def make(name):
    path = os.path.join(ROOT, "test", name)
    mu = load_mu(path)
    lv = to_levels(mu)
    m = lv.astype(np.float64) / 255.0
    s = search(m, exact=True)
    wa, wb = FootprintProjector(m).widths(s["theta"])
    c, l, sh, ang, Et = mean_mbr(lv)
    H, W = mu.shape
    fig = plt.figure(figsize=(6, 6 * H / W))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.imshow(lv, cmap="gray", vmin=0, vmax=255, interpolation="nearest")
    lw = 2.5
    for P in (corners(c, Et * sh, sh, ang), corners(c, l, l / Et, ang)):
        ax.plot(P[:, 0], P[:, 1], color="orange", lw=lw, ls=":", zorder=2)
    P = corners(c, l, sh, ang); ax.plot(P[:, 0], P[:, 1], color="red", lw=lw, ls="-", zorder=3)
    P = corners(c, wa, wb, s["theta_deg"]); ax.plot(P[:, 0], P[:, 1], color="lime", lw=lw, ls="--", zorder=4)
    ax.set_xlim(-0.5, W - 0.5); ax.set_ylim(H - 0.5, -0.5); ax.axis("off")
    handles = [Line2D([], [], color="red", lw=lw, ls="-", label=r"mean MBR, $\hat{\cal E}_{MBR}$"),
               Line2D([], [], color="lime", lw=lw, ls="--", label=r"$w_{\mathbf{a}},w_{\mathbf{b}}$ at $\hat\theta$, $\hat{\cal E}$"),
               Line2D([], [], color="orange", lw=lw, ls=":", label=r"aspect ratio $\widetilde{\cal E}_{MBR}$")]
    ax.legend(handles=handles, loc="lower right", fontsize=11, framealpha=0.9)
    out = os.path.join(ROOT, "test", name.rsplit(".", 1)[0] + "_MBRs.png")
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"{name}: E={s['E']:.4f} theta={s['theta_deg']:.1f} wa={wa:.1f} wb={wb:.1f} | mean MBR {l:.1f} x {sh:.1f} "
          f"axis {ang:.1f} E_MBR={l / sh:.4f} E~={Et:.4f} -> {out}")


if __name__ == "__main__":
    for n in (sys.argv[1:] or IMAGES):
        make(n)
