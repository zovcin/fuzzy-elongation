# -----------------------------------------------------------------
# r2_core.py -- digital model used for all experiments of the paper.
#
# A grey-level image with levels g = 0..255 is the fuzzy set
#     mu = (g / 255) on the closed unit square of every pixel.
# (pixel-footprint model).  Everything below is EXACT for that
# fuzzy set, so the theorems of Section 3 apply to the digital values:
#
#   FootprintProjector   w_a(mu), w_b(mu) exactly: Pr_a mu(t) is the largest
#                        membership of the pixel squares met by the line, and
#                        w_a is the exact integral of that step function.
#                        pi-periodic and continuous in theta.
#   search               maximising angle, n_near, relative gap
#   fuzzy_rect           alpha-cut MBR (tie rule) and the Drazic-Ralevic-Zunic
#                        rectangle [3] of every cut of the union of squares
#   moments              weighted second moments of the union of squares
#   rosin                Rosin's overlap-fitted rectangle (review/rosin_rectangularity.py)
#
# Levels: alpha-cut k is {g >= k}, k = 1..height; level 0 is the whole plane
# and is not a cut of the support (convention C2).
# -----------------------------------------------------------------
import os, sys, time
import numpy as np
import cv2
from numba import njit
from scipy.optimize import minimize_scalar
from scipy.ndimage import minimum_filter

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "review01"))
sys.path.insert(0, os.path.join(ROOT, "review"))
from r1_core import load_mu, to_levels, ang_diff, Projector as FloorProjector, hull_points_of_mask  # noqa: E402


# ================================================================= projection widths

@njit(cache=True)
def _sweep(T, M, h):
    """Exact integral of max{M_i : |t - T_i| <= h} over t (T sorted ascending).
    All intervals have the same length, so the active pixels form a sliding
    window in sorted order; a monotone deque gives its maximum."""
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
    """Exact widths of the pixel-footprint fuzzy set.

    Pruning (exact): a pixel whose four 4-neighbours all have membership >=
    its own is dropped.  The squares of its two neighbours along the axis with
    the smaller projection step cover the projection of its square, for every
    angle, so it never raises Pr_a mu."""

    def __init__(self, mu, prune=True):
        mu = np.asarray(mu, dtype=np.float64)
        if prune:
            nb = minimum_filter(np.pad(mu, 1), footprint=np.array([[0, 1, 0], [1, 0, 1], [0, 1, 0]], bool),
                                mode="constant")[1:-1, 1:-1]
            keep = (mu > 0) & (mu > nb)
        else:
            keep = mu > 0
        ys, xs = np.nonzero(keep)
        self.X = xs.astype(np.float64)
        self.Y = ys.astype(np.float64)
        self.M = mu[ys, xs]
        self.n_pixels = int((mu > 0).sum())
        self.n_kept = int(keep.sum())
        self.n_eval = 0
        self._cache = {}

    def widths(self, theta):
        key = float(theta)
        if key in self._cache:
            return self._cache[key]
        self.n_eval += 1
        c, s = np.cos(theta), np.sin(theta)
        h = 0.5 * (abs(c) + abs(s))
        out = []
        for T in (self.X * c + self.Y * s, -self.X * s + self.Y * c):
            o = np.argsort(T, kind="stable")
            out.append(_sweep(T[o], self.M[o], h))
        self._cache[key] = (out[0], out[1])
        return out[0], out[1]

    def r(self, theta):
        wa, wb = self.widths(theta)
        return wb / wa


# ================================================================= search

def _grid_peaks(proj, n):
    th = np.arange(n) * np.pi / n
    v = np.array([proj.r(t) for t in th])
    idx = [i for i in range(n) if v[i] >= v[i - 1] and v[i] >= v[(i + 1) % n]]
    return th, v, idx


def adaptive_search(proj, n0=36, n_max=288, tau=1e-4, xatol=1e-4):
    """Section 5.6 heuristic: refine every local maximum of the cyclic grid,
    keep the best, double the grid until the gain is <= tau (relative) or
    n_max is reached.  Returns the best value, angle and all refined peaks."""
    n, prev, passes = n0, None, 0
    while True:
        passes += 1
        th, v, idx = _grid_peaks(proj, n)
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
            break
        prev, n = best, 2 * n
    return dict(E=peaks[0][0], theta=peaks[0][1], peaks=peaks, n_final=n, passes=passes,
                n_eval=proj.n_eval)


def simple_search(proj, n=36):
    """The search of the submitted paper: grid of n angles, one bounded refinement."""
    th, v, _ = _grid_peaks(proj, n)
    i = int(np.argmax(v))
    step = np.pi / n
    res = minimize_scalar(lambda t: -proj.r(t), bounds=(th[i] - step, th[i] + step), method="bounded")
    t, val = float(res.x), float(-res.fun)
    if v[i] > val:
        t, val = float(th[i]), float(v[i])
    return dict(E=val, theta=t % np.pi, n_eval=proj.n_eval)


def merge_peaks(peaks, sep_deg=5.0):
    """Distinct local maxima (value, theta) sorted by value, merged when closer than sep_deg."""
    out = []
    for v, t in sorted(peaks, reverse=True):
        if all(ang_diff(np.degrees(t), np.degrees(t2)) > sep_deg for _, t2 in out):
            out.append((v, t))
    return out


def reliability(peaks, near=0.01):
    """n_near = number of distinct local maxima within `near` of the best;
    gap = (r1 - r2) / r1 for the two largest distinct local maxima."""
    m = merge_peaks(peaks)
    r1 = m[0][0]
    n_near = sum(1 for v, _ in m if v >= (1 - near) * r1)
    gap = (r1 - m[1][0]) / r1 if len(m) > 1 else float('nan')   # one maximum: no rival
    return n_near, float(gap)


def search(mu, n0=36, n_max=288, tau=1e-4, exact=True):
    """Maximising angle of the footprint r(theta).

    exact=True : adaptive search directly on the footprint widths.
    exact=False: adaptive search on the (fast) floor widths, then every peak
                 within 2 % of the best is refined on the footprint widths."""
    fp = FootprintProjector(mu)
    if exact:
        res = adaptive_search(fp, n0, n_max, tau)
        peaks = res["peaks"]
    else:
        fl = FloorProjector(mu)
        res = adaptive_search(fl, n0, n_max, tau)
        step = np.pi / res["n_final"]
        peaks = []
        for v, t in merge_peaks(res["peaks"]):
            if v < 0.98 * res["E"]:
                peaks.append((v, t))          # floor value is close enough for the gap
                continue
            r = minimize_scalar(lambda x: -fp.r(x), bounds=(t - step, t + step), method="bounded",
                                options=dict(xatol=1e-4))
            peaks.append((float(-r.fun), float(r.x) % np.pi))
        peaks.sort(reverse=True)
    n_near, gap = reliability(peaks)
    E, th = peaks[0]
    return dict(E=E, theta=th, theta_deg=float(np.degrees(th)), axis_deg=float((np.degrees(th) + 90) % 180),
                n_near=n_near, gap=gap, n_eval=fp.n_eval + (0 if exact else res["n_eval"]),
                n_final=res["n_final"], peaks=[(v, float(np.degrees(t))) for v, t in merge_peaks(peaks)[:5]])


def dense_reference(mu, step_deg=0.1, fine_deg=0.01, top=3):
    """Reference maximum: footprint r on a 0.1 deg grid, then 0.01 deg around the best peaks."""
    fp = FootprintProjector(mu)
    n = int(round(180 / step_deg))
    th = np.arange(n) * np.pi / n
    v = np.array([fp.r(t) for t in th])
    idx = [i for i in range(n) if v[i] >= v[i - 1] and v[i] >= v[(i + 1) % n]]
    idx = sorted(idx, key=lambda i: -v[i])[:top]
    best = (float(v.max()), float(th[int(np.argmax(v))]))
    peaks = []
    for i in idx:
        fine = th[i] + np.radians(np.arange(-step_deg, step_deg + 1e-9, fine_deg))
        fv = np.array([fp.r(t) for t in fine])
        k = int(np.argmax(fv))
        peaks.append((float(fv[k]), float(fine[k] % np.pi)))
        if fv[k] > best[0]:
            best = (float(fv[k]), float(fine[k] % np.pi))
    return dict(E=best[0], theta=best[1], theta_deg=float(np.degrees(best[1])), curve=(th, v),
                peaks=peaks, n_eval=fp.n_eval)


# ================================================================= rectangles of the alpha-cuts

def _rect_candidates(hull):
    """Directions to test for a rectangle about (convex hull of pixel centres) + unit square:
    the edges of the hull and the two axes (edges of the square), Freeman--Shapira."""
    dirs = [np.array([1.0, 0.0]), np.array([0.0, 1.0])]
    if len(hull) >= 2:
        e = np.roll(hull, -1, axis=0) - hull if len(hull) > 2 else (hull[1:] - hull[:1])
        ln = np.hypot(e[:, 0], e[:, 1])
        e = e[ln > 0] / ln[ln > 0, None]
        dirs.extend(list(e))
    U = np.array(dirs)
    V = np.column_stack([-U[:, 1], U[:, 0]])
    return U, V


def cut_rectangles(hull, tie_tol=1e-6):
    """MBR (tie rule: largest aspect ratio among areas within tie_tol of the minimum)
    and the [3] rectangle (largest aspect ratio over all candidate directions) of the
    union of the unit squares of the pixels whose centres have convex hull `hull`."""
    U, V = _rect_candidates(hull)
    pu, pv = hull @ U.T, hull @ V.T
    h = np.abs(U[:, 0]) + np.abs(U[:, 1])                   # width of a unit square along u (= along v)
    eu = pu.max(axis=0) - pu.min(axis=0) + h
    ev = pv.max(axis=0) - pv.min(axis=0) + h
    lo, hi = np.minimum(eu, ev), np.maximum(eu, ev)
    ratio = hi / lo
    area = eu * ev

    def pack(i):
        long_dir = U[i] if eu[i] >= ev[i] else V[i]
        return dict(long=float(hi[i]), short=float(lo[i]),
                    angle=float(np.degrees(np.arctan2(long_dir[1], long_dir[0])) % 180.0))
    amin = area.min()
    cand = np.flatnonzero(area <= amin * (1 + tie_tol))
    i_mbr = int(cand[np.argmax(ratio[cand])])
    i_d3 = int(np.argmax(ratio))
    out = dict(mbr=pack(i_mbr), d3=pack(i_d3), n_ties=int(len(cand)))
    return out


def _circmean(angles_deg, w=None):
    A = np.radians(2 * np.asarray(angles_deg))
    w = np.ones_like(A) if w is None else np.asarray(w, float)
    C, S = (w * np.cos(A)).sum() / w.sum(), (w * np.sin(A)).sum() / w.sum()
    return float(np.degrees(np.arctan2(S, C)) / 2 % 180), float(np.hypot(C, S))


def fuzzy_rect(levels, tie_tol=1e-6):
    """alpha-cut aggregation (Definition 2 and Remark 2) of the MBR and of the [3] rectangle.
    Every non-empty cut k = 1..height counts.  With pixel squares no cut is degenerate (s >= 1)."""
    ys, xs = np.nonzero(levels)
    lv = levels[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    height = int(lv.max())
    rows = []
    for k in range(1, height + 1):
        hull = hull_points_of_mask(lv >= k)
        rows.append(cut_rectangles(hull, tie_tol))
    out = dict(height=height, n_cuts=len(rows), n_ties_max=max(r["n_ties"] for r in rows))
    for key in ("mbr", "d3"):
        L = np.array([r[key]["long"] for r in rows])
        S = np.array([r[key]["short"] for r in rows])
        ang, R = _circmean([r[key]["angle"] for r in rows])
        out[key] = dict(E=float(L.sum() / S.sum()), E_tilde=float((L / S).mean()), angle=ang, R=R,
                        mean_long=float(L.mean()), mean_short=float(S.mean()))
    return out


def crisp_rect(mask):
    """Classical MBR and [3] of one crisp set (union of pixel squares)."""
    r = cut_rectangles(hull_points_of_mask(mask))
    return dict(E_MBR=r["mbr"]["long"] / r["mbr"]["short"], mbr_axis=r["mbr"]["angle"],
                E_D3=r["d3"]["long"] / r["d3"]["short"], d3_axis=r["d3"]["angle"])


# ================================================================= moments

def moments(mu):
    """Membership-weighted second moments of the union of pixel squares
    (each square adds 1/12 to both variances).  E = sqrt(l1/l2), long-axis angle."""
    mu = np.asarray(mu, np.float64)
    H, W = mu.shape
    M = mu.sum()
    x = np.arange(W, dtype=np.float64)
    y = np.arange(H, dtype=np.float64)
    col, row = mu.sum(axis=0), mu.sum(axis=1)
    cx, cy = (col * x).sum() / M, (row * y).sum() / M
    mxx = (col * (x - cx) ** 2).sum() / M + 1 / 12
    myy = (row * (y - cy) ** 2).sum() / M + 1 / 12
    mxy = ((mu * (y - cy)[:, None]).sum(axis=0) * (x - cx)).sum() / M
    ev = np.linalg.eigvalsh(np.array([[mxx, mxy], [mxy, myy]]))
    return dict(E=float(np.sqrt(ev[1] / ev[0])), angle=float(0.5 * np.degrees(np.arctan2(2 * mxy, mxx - myy)) % 180))


# ================================================================= Rosin

def rosin(mu):
    """Rosin's robust rectangle: maximise the fuzzy IoU (t-norm min) of a rectangle
    with mu.  Optimiser: Powell (xtol 1e-4, ftol 1e-6, maxiter 4000) with orientation
    restarts at -12, -6, 0, 6, 12 degrees, on mu blurred with sigma = 2.5 px
    (review/rosin_rectangularity.py).  Two starting rectangles: the minimum-area
    rectangle of the support, and the rectangle with the same centroid and second
    moments as mu (sides sqrt(12 lambda)).  The fit with the larger IoU is kept."""
    import rosin_rectangularity as rr
    mu = np.asarray(mu, np.float64)

    def moment_start(m):
        H, W = m.shape
        y, x = np.mgrid[:H, :W]
        M = m.sum(); cx, cy = (m * x).sum() / M, (m * y).sum() / M
        cxx = (m * (x - cx) ** 2).sum() / M; cyy = (m * (y - cy) ** 2).sum() / M; cxy = (m * (x - cx) * (y - cy)).sum() / M
        ev, V = np.linalg.eigh(np.array([[cxx, cxy], [cxy, cyy]]))
        ang = np.degrees(np.arctan2(V[1, 1], V[0, 1]))
        return np.array([cx, cy, np.sqrt(12 * ev[1]), np.sqrt(12 * ev[0]), ang], dtype=np.float64)

    orig = rr.initial_rectangle
    best = None
    try:
        for init in (orig, moment_start):
            rr.initial_rectangle = init
            r = rr.fit_robust_rectangle(mu)
            if best is None or r["R_R"] > best["R_R"]:
                best = r
    finally:
        rr.initial_rectangle = orig
    cx, cy, w, h, th = best["rect"]
    w, h = abs(w), abs(h)
    ang = th if w >= h else th + 90
    return dict(E=float(max(w, h) / min(w, h)), angle=float(ang % 180), iou=float(best["R_R"]))


# ================================================================= everything for one image

def describe(mu, exact=True, with_rosin=True, mbr_open=False):
    levels = to_levels(mu)
    m = levels.astype(np.float64) / 255.0
    t0 = time.perf_counter()
    s = search(m, exact=exact)
    t1 = time.perf_counter()
    fr = fuzzy_rect(levels)
    t2 = time.perf_counter()
    mo = moments(m)
    out = dict(E=s["E"], theta=s["theta_deg"], proj_axis=s["axis_deg"], n_near=s["n_near"], gap=s["gap"],
               n_eval=s["n_eval"], peaks=s["peaks"],
               E_MBR=fr["mbr"]["E"], E_MBR_tilde=fr["mbr"]["E_tilde"], mbr_axis=fr["mbr"]["angle"],
               mbr_R=fr["mbr"]["R"], E_D3=fr["d3"]["E"], E_D3_tilde=fr["d3"]["E_tilde"],
               d3_axis=fr["d3"]["angle"], d3_R=fr["d3"]["R"], height=fr["height"], n_ties_max=fr["n_ties_max"],
               E_mom=mo["E"], mom_axis=mo["angle"], t_search=t1 - t0, t_rect=t2 - t1)
    if mbr_open:
        lo = cv2.morphologyEx(levels, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        fo = fuzzy_rect(lo)
        out.update(E_MBR_open=fo["mbr"]["E"], mbr_open_axis=fo["mbr"]["angle"])
    if with_rosin:
        t3 = time.perf_counter()
        ro = rosin(m)
        out.update(E_rosin=ro["E"], rosin_axis=ro["angle"], t_rosin=time.perf_counter() - t3)
    return out
