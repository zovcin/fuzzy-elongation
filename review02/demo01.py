#!/usr/bin/env python3
# -----------------------------------------------------------------------------
# demo01.py -- the elongations of Tables 1 and 2 on the fuzzy cut square.
#
# The fuzzy cut square has 255 different alpha-cuts. The demo computes:
#
#   E          projection-based elongation of the fuzzy set (Definition 1)
#   E_MBR      ratio of sums: (sum of long sides) / (sum of short sides) of the
#              minimum-area bounding rectangles of the alpha-cuts (Definition 3)
#   E~_MBR     mean of the aspect ratios of the cut rectangles (Remark 2)
#   R          resultant length of the long-side directions of the cuts
#              (1 = all cuts agree, 0 = no common direction)
#   [3]        rectangle of Drazic, Ralevic and Zunic on every cut, ratio of sums
#   Mom.       membership-weighted second moments
#   Rosin      Rosin's overlap-fitted rectangle on the fuzzy membership
#   Comp.      largest number of connected components of an alpha-cut
#
# It also lists the rectangle of a few single alpha-cuts, so you can see how
# E_MBR is built from them.
#
# The file is self-contained. It repeats the code of r2_core.py, r1_core.py
# and rosin_rectangularity.py that these values need, so it can be read from
# top to bottom. Keep the image fuzzy_hexagon_bw.png in the same folder.
#
# Any other image works too, crisp or fuzzy. For a crisp image all alpha-cuts
# are the same set, so E_MBR = E~_MBR is the classical MBR aspect ratio.
#
# Digital model (pixel footprint): a grey image with levels g = 0..255 is the
# fuzzy set with membership g/255 on the closed unit square of every pixel.
# The alpha-cut k is {g >= k}, k = 1..255.
#
# Usage:
#     python3 demo01.py                    # the fuzzy cut square of Table 1
#     python3 demo01.py image.png          # any other image
#     python3 demo01.py --no-rosin         # skip Rosin's fit
#
# Requires: numpy, scipy, opencv-python, numba, pillow (see requirements.txt).
# -----------------------------------------------------------------------------
import os
import sys
import time

import cv2
import numpy as np
from numba import njit
from PIL import Image
from scipy.ndimage import minimum_filter
from scipy.optimize import minimize, minimize_scalar

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_IMAGE = os.path.join(HERE, "fuzzy_hexagon_bw.png")

# Row "fuzzy cut square" of Table 1 (elongations) and Table 2 (long axes, degrees).
# None: the paper reports no direction (elongation below 1.01, or R < 0.5).
TABLE1 = dict(E=1.3180, n_near=1, MBR=1.0022, MBR_t=1.0022, R=1.00, D3=1.3180, mom=1.1525, rosin=1.0071, comp=1)
TABLE2 = dict(E=30.2, MBR=None, D3=30.2, mom=29.6, rosin=None)


# ============================================================================ loading

def load_mu(path):
    """Membership in [0, 1], large on the object. The image is inverted when
    its 10-pixel border is bright on average (dark object on white paper)."""
    img = np.array(Image.open(path).convert("L"), dtype=np.float64) / 255.0
    b = 10
    border = np.concatenate([img[:b].ravel(), img[-b:].ravel(), img[b:-b, :b].ravel(), img[b:-b, -b:].ravel()])
    if border.mean() > 0.5:
        img = 1.0 - img
    return img


def to_levels(mu):
    """Integer grey levels 0..255 of a membership array."""
    return np.round(np.clip(mu, 0.0, 1.0) * 255).astype(np.uint8)


def ang_diff(a, b):
    """Smallest difference of two axis angles in degrees (mod 180)."""
    d = abs((a - b) % 180.0)
    return min(d, 180.0 - d)


# ============================================================================ 1. projection-based elongation E

@njit(cache=True)
def _sweep(T, M, h):
    """Exact integral over t of max{M_i : |t - T_i| <= h}, for T sorted ascending.
    All intervals have the same length, so the active pixels form a sliding
    window in sorted order. A monotone deque gives its maximum."""
    n = T.shape[0]
    dq = np.empty(n, np.int64)
    a = 0
    b = 0
    i = 0
    j = 0
    w = 0.0
    t = T[0] - h
    while j < n:
        ne = T[i] - h if i < n else np.inf
        nl = T[j] + h
        tn = ne if ne <= nl else nl
        if b > a:
            w += (tn - t) * M[dq[a]]
        t = tn
        if ne <= nl:
            while b > a and M[dq[b - 1]] <= M[i]:
                b -= 1
            dq[b] = i
            b += 1
            i += 1
        else:
            if b > a and dq[a] == j:
                a += 1
            j += 1
    return w


class FootprintProjector:
    """Exact widths w_a(mu) and w_b(mu) of the pixel-footprint fuzzy set.

    The projection of a pixel square onto a direction is an interval of
    half-length h = (|cos t| + |sin t|) / 2 around the projected centre.
    Pr_a mu(t) is the largest membership of the squares that the line meets,
    and w_a is the integral of this step function (Lemma 1).

    Pruning (exact): a pixel whose four 4-neighbours all have membership >= its
    own never raises Pr_a mu, so it is dropped."""

    def __init__(self, mu):
        mu = np.asarray(mu, dtype=np.float64)
        cross = np.array([[0, 1, 0], [1, 0, 1], [0, 1, 0]], bool)
        nb = minimum_filter(np.pad(mu, 1), footprint=cross, mode="constant")[1:-1, 1:-1]
        keep = (mu > 0) & (mu > nb)
        ys, xs = np.nonzero(keep)
        self.X, self.Y, self.M = xs.astype(np.float64), ys.astype(np.float64), mu[ys, xs]
        self.n_eval = 0
        self._cache = {}

    def widths(self, theta):
        key = float(theta)
        if key not in self._cache:
            self.n_eval += 1
            c, s = np.cos(theta), np.sin(theta)
            h = 0.5 * (abs(c) + abs(s))
            out = []
            for T in (self.X * c + self.Y * s, -self.X * s + self.Y * c):     # along a, along b
                o = np.argsort(T, kind="stable")
                out.append(_sweep(T[o], self.M[o], h))
            self._cache[key] = (out[0], out[1])
        return self._cache[key]

    def r(self, theta):
        wa, wb = self.widths(theta)
        return wb / wa


def adaptive_search(proj, n0=36, n_max=288, tau=1e-4, xatol=1e-4):
    """Hybrid search: evaluate r on a cyclic grid of n angles in [0, pi), refine
    every local maximum with a bounded scalar optimiser, keep the best, and
    double the grid until the gain is at most tau (relative) or n = n_max."""
    n, prev = n0, None
    while True:
        th = np.arange(n) * np.pi / n
        v = np.array([proj.r(t) for t in th])
        idx = [i for i in range(n) if v[i] >= v[i - 1] and v[i] >= v[(i + 1) % n]]
        step = np.pi / n
        peaks = []
        for i in idx:
            res = minimize_scalar(lambda t: -proj.r(t), bounds=(th[i] - step, th[i] + step),
                                  method="bounded", options=dict(xatol=xatol))
            t, val = float(res.x), float(-res.fun)
            if v[i] > val:
                t, val = float(th[i]), float(v[i])
            peaks.append((val, t % np.pi))
        peaks.sort(reverse=True)
        best = peaks[0][0]
        if (prev is not None and best - prev <= tau * best) or n >= n_max:
            return peaks
        prev, n = best, 2 * n


def merge_peaks(peaks, sep_deg=5.0):
    """Distinct local maxima (value, theta), merged when closer than sep_deg."""
    out = []
    for v, t in sorted(peaks, reverse=True):
        if all(ang_diff(np.degrees(t), np.degrees(t2)) > sep_deg for _, t2 in out):
            out.append((v, t))
    return out


def elongation_projection(mu):
    """E = max over theta of w_b / w_a, the maximising angle, n_near (number of
    distinct local maxima within 1 % of the best) and the relative gap."""
    proj = FootprintProjector(mu)
    m = merge_peaks(adaptive_search(proj))
    E, theta = m[0]
    n_near = sum(1 for v, _ in m if v >= 0.99 * E)
    gap = (E - m[1][0]) / E if len(m) > 1 else float("nan")
    return dict(E=E, theta_deg=float(np.degrees(theta)), axis_deg=float((np.degrees(theta) + 90) % 180),
                n_near=n_near, gap=gap, n_eval=proj.n_eval)


# ============================================================================ 2. MBR and 3. the rectangle of [3]

def hull_points_of_mask(mask):
    """Convex hull (x, y) of the pixel centres of a boolean mask. Only the
    leftmost and rightmost pixel of a row can be a hull vertex."""
    rows = np.flatnonzero(mask.any(axis=1))
    sub = mask[rows]
    left = sub.argmax(axis=1)
    right = sub.shape[1] - 1 - sub[:, ::-1].argmax(axis=1)
    pts = np.concatenate([np.column_stack([left, rows]), np.column_stack([right, rows])])
    return cv2.convexHull(pts.astype(np.int32)).reshape(-1, 2).astype(np.float64)


def cut_rectangles(hull, tie_tol=1e-6):
    """Bounding rectangles of the union of the pixel squares, for the directions
    of the hull edges and the two image axes (Freeman and Shapira).

    MBR: the smallest area. Among areas within tie_tol of the minimum, the one
         with the largest aspect ratio (tie rule).
    [3]: the largest aspect ratio over all these directions."""
    dirs = [np.array([1.0, 0.0]), np.array([0.0, 1.0])]
    if len(hull) >= 2:
        e = np.roll(hull, -1, axis=0) - hull if len(hull) > 2 else hull[1:] - hull[:1]
        ln = np.hypot(e[:, 0], e[:, 1])
        dirs.extend(list(e[ln > 0] / ln[ln > 0, None]))
    U = np.array(dirs)
    V = np.column_stack([-U[:, 1], U[:, 0]])
    pu, pv = hull @ U.T, hull @ V.T
    h = np.abs(U[:, 0]) + np.abs(U[:, 1])          # width of one pixel square along u
    eu = pu.max(axis=0) - pu.min(axis=0) + h
    ev = pv.max(axis=0) - pv.min(axis=0) + h
    lo, hi = np.minimum(eu, ev), np.maximum(eu, ev)
    ratio, area = hi / lo, eu * ev

    def pack(i):
        long_dir = U[i] if eu[i] >= ev[i] else V[i]
        return dict(long=float(hi[i]), short=float(lo[i]),
                    angle=float(np.degrees(np.arctan2(long_dir[1], long_dir[0])) % 180.0))

    cand = np.flatnonzero(area <= area.min() * (1 + tie_tol))
    return dict(mbr=pack(int(cand[np.argmax(ratio[cand])])), d3=pack(int(np.argmax(ratio))))


def _circmean(angles_deg):
    """Mean of axis angles (period 180 degrees) and its resultant length R."""
    A = np.radians(2 * np.asarray(angles_deg))
    C, S = np.cos(A).mean(), np.sin(A).mean()
    return float(np.degrees(np.arctan2(S, C)) / 2 % 180), float(np.hypot(C, S))


# ============================================================================ 4. moments

def elongation_moments(mu):
    """Membership-weighted second moments of the union of pixel squares (each
    square adds 1/12 to both variances). E = sqrt(lambda1 / lambda2)."""
    mu = np.asarray(mu, np.float64)
    H, W = mu.shape
    M = mu.sum()
    x, y = np.arange(W, dtype=np.float64), np.arange(H, dtype=np.float64)
    col, row = mu.sum(axis=0), mu.sum(axis=1)
    cx, cy = (col * x).sum() / M, (row * y).sum() / M
    mxx = (col * (x - cx) ** 2).sum() / M + 1 / 12
    myy = (row * (y - cy) ** 2).sum() / M + 1 / 12
    mxy = ((mu * (y - cy)[:, None]).sum(axis=0) * (x - cx)).sum() / M
    ev = np.linalg.eigvalsh(np.array([[mxx, mxy], [mxy, myy]]))
    return dict(E=float(np.sqrt(ev[1] / ev[0])),
                axis_deg=float(0.5 * np.degrees(np.arctan2(2 * mxy, mxx - myy)) % 180))


# ============================================================================ 5. Rosin's fitted rectangle

def _rect_mask(params, shape):
    """Crisp membership of the oriented rectangle (cx, cy, w, h, theta_deg)."""
    cx, cy, w, h, th = params
    box = cv2.boxPoints(((cx, cy), (abs(w), abs(h)), th)).astype(np.int32)
    m = np.zeros(shape, np.uint8)
    cv2.fillConvexPoly(m, box, 1)
    return m.astype(np.float64)


def _iou(mu_S, mu_R):
    """Fuzzy Jaccard index with t-norm min and t-conorm max."""
    union = np.maximum(mu_S, mu_R).sum()
    return np.minimum(mu_S, mu_R).sum() / union if union > 0 else 0.0


def _fit(mu, start, sigma=2.5, restarts=(-12.0, -6.0, 0.0, 6.0, 12.0)):
    """Maximise the IoU of a rectangle with mu by Powell's method, with
    restarts of the orientation. The optimiser sees mu blurred with sigma, which
    smooths the piecewise-constant objective. The final IoU uses mu itself."""
    ys, xs = np.nonzero(mu > 0)
    pad = int(max(20, 0.15 * np.hypot(xs.max() - xs.min(), ys.max() - ys.min())))
    H, W = mu.shape
    X0, Y0 = max(0, xs.min() - pad), max(0, ys.min() - pad)
    sub = mu[Y0:min(H, ys.max() + pad + 1), X0:min(W, xs.max() + pad + 1)]
    target = cv2.GaussianBlur(sub, (0, 0), sigma)

    def neg_iou(p):
        if abs(p[2]) < 1.0 or abs(p[3]) < 1.0:
            return 1.0
        return -_iou(target, _rect_mask(p, sub.shape))

    p0 = start(mu) - np.array([X0, Y0, 0, 0, 0], dtype=np.float64)
    best = None
    for dth in restarts:
        p = p0.copy()
        p[4] += dth
        res = minimize(neg_iou, p, method="Powell", options=dict(maxiter=4000, xtol=1e-4, ftol=1e-6))
        if best is None or res.fun < best.fun:
            best = res
    return best.x, _iou(sub, _rect_mask(best.x, sub.shape))


def _start_mbr(mu):
    """Start 1: the minimum-area rectangle of the support (OpenCV)."""
    ys, xs = np.nonzero(mu > 0)
    (cx, cy), (w, h), ang = cv2.minAreaRect(np.column_stack([xs, ys]).astype(np.float32))
    return np.array([cx, cy, w, h, ang], dtype=np.float64)


def _start_moments(mu):
    """Start 2: the rectangle with the centroid and second moments of mu
    (sides sqrt(12 lambda))."""
    H, W = mu.shape
    y, x = np.mgrid[:H, :W]
    M = mu.sum()
    cx, cy = (mu * x).sum() / M, (mu * y).sum() / M
    C = np.array([[(mu * (x - cx) ** 2).sum(), (mu * (x - cx) * (y - cy)).sum()],
                  [(mu * (x - cx) * (y - cy)).sum(), (mu * (y - cy) ** 2).sum()]]) / M
    ev, V = np.linalg.eigh(C)
    return np.array([cx, cy, np.sqrt(12 * ev[1]), np.sqrt(12 * ev[0]),
                     np.degrees(np.arctan2(V[1, 1], V[0, 1]))], dtype=np.float64)


def elongation_rosin(mu):
    """Rosin's robust rectangle (Rosin 2003, Section 3.3), fitted from both
    starts. The fit with the larger IoU is kept. E = long side / short side."""
    mu = np.asarray(mu, np.float64)
    fits = [_fit(mu, s) for s in (_start_mbr, _start_moments)]
    (cx, cy, w, h, th), iou = max(fits, key=lambda f: f[1])
    w, h = abs(w), abs(h)
    return dict(E=float(max(w, h) / min(w, h)), axis_deg=float((th if w >= h else th + 90) % 180), iou=float(iou))


# ============================================================================ fuzzy aggregation and demo


def cut_table(mu):
    """Rectangles of every alpha-cut k = 1..height (k = grey level).
    Returns one row per cut: long and short side and long-axis angle of the
    MBR and of the [3] rectangle."""
    levels = to_levels(mu)
    ys, xs = np.nonzero(levels)
    lv = levels[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    rows = []
    for k in range(1, int(lv.max()) + 1):
        r = cut_rectangles(hull_points_of_mask(lv >= k))
        rows.append(dict(k=k, mbr=r["mbr"], d3=r["d3"]))
    return lv, rows


def aggregate(rows, key):
    """Ratio of sums (Definition 3), mean of ratios (Remark 2), circular mean
    of the long-side directions and its resultant length R."""
    L = np.array([r[key]["long"] for r in rows])
    S = np.array([r[key]["short"] for r in rows])
    ang, R = _circmean([r[key]["angle"] for r in rows])
    return dict(E=float(L.sum() / S.sum()), E_tilde=float((L / S).mean()), axis_deg=ang, R=R)


def max_components(lv, n_levels=16):
    """Largest number of 8-connected components over 16 evenly spaced cuts."""
    ks = sorted(set(np.linspace(1, int(lv.max()), n_levels).astype(int)))
    return max(cv2.connectedComponents((lv >= k).astype(np.uint8), connectivity=8)[0] - 1 for k in ks)


def axis_or_dash(E, ax, R=1.0):
    """The paper reports a direction only if E >= 1.01 and R >= 0.5."""
    return f"{ax:6.1f}°" if E >= 1.01 and R >= 0.5 else "    ---"


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    with_rosin = "--no-rosin" not in sys.argv
    path = args[0] if args else DEFAULT_IMAGE
    default = os.path.abspath(path) == os.path.abspath(DEFAULT_IMAGE)
    mu = to_levels(load_mu(path)).astype(np.float64) / 255.0
    print(f"image: {path}  ({mu.shape[1]} x {mu.shape[0]} pixels, "
          f"{len(np.unique(to_levels(mu)))} grey levels)\n")

    t = time.perf_counter()
    p = elongation_projection(mu)
    t_proj = time.perf_counter() - t
    t = time.perf_counter()
    lv, rows = cut_table(mu)
    mbr, d3 = aggregate(rows, "mbr"), aggregate(rows, "d3")
    t_rect = time.perf_counter() - t
    mo = elongation_moments(mu)
    comp = max_components(lv)
    ro = None
    if with_rosin:
        print("Fitting Rosin's rectangle (a minute or two) ...\n")
        t = time.perf_counter()
        ro = elongation_rosin(mu)
        t_rosin = time.perf_counter() - t

    # ---------------------------------------------------------------- a few single alpha-cuts
    print("Minimum-area bounding rectangles of single alpha-cuts (k = grey level, alpha = k/255):")
    print(f"{'k':>5s} {'alpha':>6s} {'long':>9s} {'short':>9s} {'ratio':>7s} {'axis':>7s}")
    for k in sorted(set([1, 32, 64, 96, 128, 160, 192, 224, len(rows)])):
        r = rows[k - 1]["mbr"]
        print(f"{k:5d} {k / 255:6.3f} {r['long']:9.2f} {r['short']:9.2f} {r['long'] / r['short']:7.4f} {r['angle']:6.1f}°")
    print(f"E_MBR = sum(long) / sum(short) over all {len(rows)} cuts\n")

    # ---------------------------------------------------------------- the descriptors
    res = [("E (projection)", p["E"], "E", axis_or_dash(p["E"], p["axis_deg"]), f"n_near = {p['n_near']}"),
           ("E_MBR (Def. 3)", mbr["E"], "MBR", axis_or_dash(mbr["E"], mbr["axis_deg"], mbr["R"]),
            f"R = {mbr['R']:.2f}"),
           ("E~_MBR (Rem. 2)", mbr["E_tilde"], "MBR_t", "", ""),
           ("[3]", d3["E"], "D3", axis_or_dash(d3["E"], d3["axis_deg"], d3["R"]), f"R = {d3['R']:.2f}"),
           ("Moments", mo["E"], "mom", axis_or_dash(mo["E"], mo["axis_deg"]), "")]
    if ro is not None:
        res.append(("Rosin", ro["E"], "rosin", axis_or_dash(ro["E"], ro["axis_deg"]),
                    f"IoU = {ro['iou']:.4f}, {t_rosin:.0f} s"))

    axis_key = dict(E="E", MBR="MBR", D3="D3", mom="mom", rosin="rosin")
    print(f"{'descriptor':16s} {'elongation':>10s} {'Table 1':>8s}   {'long axis':>9s} {'Table 2':>8s}  note")
    for name, E, key, ax, note in res:
        if default:
            ref = f"{TABLE1[key]:8.4f}"
            if key in axis_key:
                t2 = TABLE2[axis_key[key]]
                ref2 = f"{t2:7.1f}°" if t2 is not None else "     ---"
            else:
                ref2 = ""
        else:
            ref, ref2 = "", ""
        print(f"{name:16s} {E:10.4f} {ref:>8s}   {ax:>9s} {ref2:>8s}  {note}")
    print(f"\nLargest number of components of an alpha-cut: {comp}" + (f"  (Table 1: {TABLE1['comp']})" if default else ""))
    if default and ro is None:
        print("Rosin skipped (--no-rosin). Table 1 gives 1.0071.")
    print(f"Times: projection {t_proj:.2f} s, rectangles of all cuts {t_rect:.2f} s.")
    print("Long axes are in degrees mod 180, in image coordinates (row index grows downwards).")
    print("The projection axis is theta + 90°, the direction of the larger width w_b.")


if __name__ == "__main__":
    main()
