# -----------------------------------------------------------------
# r1_core.py -- shared library: image loading, projection widths and
# alpha-cut helpers, used by the scripts in ../review02.
#
# Everything the other r1_*.py scripts need lives here:
#
#   load_mu, to_levels          image -> membership (paper convention)
#   Projector                   projection widths w_a, w_b (fast scatter-max,
#                               numerically identical to the paper's
#                               np.maximum.at binning)
#   simple_search               the paper's search (36 angles + refinement)
#   robust_search               Section 5.6 search (all local maxima, doubling)
#   moment_descriptor           membership-weighted second-moment baseline
#   mbr_calipers                exact rotating calipers WITH the tie rule
#   fuzzy_mbr                   E_MBR, E~_MBR, mean orientation over alpha-cuts,
#                               integrated up to the height of mu
#   hull_width_curve            w_a(mu) for all angles at once from the convex
#                               hulls of the alpha-cut components (Lemma 1)
#   cut_components              number of connected components per alpha-cut
#   describe                    all descriptors of one image in one dict
#
# Conventions (same as mbr_projection_overlay.py):
#   * pixel (x, y) = (column, row), y grows downwards;
#   * a(theta) = (cos, sin), b(theta) = (-sin, cos);
#   * r(theta) = w_b / w_a, E = max r, the shape is stretched along b(theta*),
#     so its long axis has angle theta* + 90 deg (mod 180);
#   * all angles reported in degrees mod 180.
# -----------------------------------------------------------------
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import cv2
import numpy as np
from PIL import Image
from scipy.optimize import minimize_scalar

cv2.setNumThreads(1)

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
OUT = os.path.join(HERE, "out")
os.makedirs(OUT, exist_ok=True)


# ----------------------------------------------------------------- loading

def background_is_white(arr, bw=10):
    top, bottom = arr[:bw, :], arr[-bw:, :]
    left, right = arr[bw:-bw, :bw], arr[bw:-bw, -bw:]
    border = np.concatenate([top.ravel(), bottom.ravel(), left.ravel(), right.ravel()])
    return border.mean() > 0.5


def load_mu(path):
    """mu in [0,1], large on the object (inverted when the border is bright).
    Identical to mbr_projection_overlay.load_mu."""
    img = np.array(Image.open(path).convert("L"), dtype=np.float64) / 255.0
    if background_is_white(img):
        img = 1.0 - img
    return img


def to_levels(mu):
    """Integer grey levels 0..255 of a membership array."""
    return np.round(np.clip(mu, 0.0, 1.0) * 255).astype(np.uint8)


def ang_diff(a, b):
    """Smallest difference of two axis angles in degrees (mod 180)."""
    d = abs((a - b) % 180.0)
    return min(d, 180.0 - d)


# ----------------------------------------------------------------- projection widths

class Projector:
    """Projection widths of a digital fuzzy set, as in Section 5 of the paper:
    floor the rotated coordinate, take the maximum membership per unit bin,
    sum the bins.

    Speed-ups against the paper's code, with identical results:
      * pixels with mu == 0 are dropped (they never raise a maximum);
      * pixels are sorted once by membership, so that the plain fancy
        assignment prof[bins] = MU keeps the LAST, i.e. the largest, value.
        This replaces the slow np.maximum.at.
    """

    def __init__(self, mu):
        mu = np.asarray(mu, dtype=np.float64)
        ys, xs = np.nonzero(mu > 0)
        m = mu[ys, xs]
        order = np.argsort(m, kind="stable")
        self.X = xs[order].astype(np.float64)
        self.Y = ys[order].astype(np.float64)
        self.M = m[order]
        self.n_eval = 0
        self._cache = {}

    def _width(self, coord):
        b = np.floor(coord).astype(np.int64)
        b -= b.min()
        prof = np.zeros(int(b.max()) + 1)
        prof[b] = self.M  # ascending M: last write per bin is the maximum
        return prof.sum()

    def widths(self, theta):
        key = float(theta)
        if key in self._cache:
            return self._cache[key]
        self.n_eval += 1
        c, s = np.cos(theta), np.sin(theta)
        wa = self._width(self.X * c + self.Y * s)
        wb = self._width(-self.X * s + self.Y * c)
        self._cache[key] = (wa, wb)
        return wa, wb

    def r(self, theta):
        wa, wb = self.widths(theta)
        return wb / (wa + 1e-12)

    def profile(self, theta):
        """Pr_a mu on the unit bins (for plots and checks)."""
        c, s = np.cos(theta), np.sin(theta)
        b = np.floor(self.X * c + self.Y * s).astype(np.int64)
        b -= b.min()
        prof = np.zeros(int(b.max()) + 1)
        prof[b] = self.M
        return prof


def widths_maximum_at(mu, theta):
    """The paper's original implementation (np.maximum.at over ALL pixels).
    Kept only as a reference for r1_selftest.py and r1_timing.py."""
    H, W = mu.shape
    YS, XS = np.indices((H, W))
    XS = XS.ravel().astype(np.float64)
    YS = YS.ravel().astype(np.float64)
    MU = mu.ravel()
    c, s = np.cos(theta), np.sin(theta)

    def integral(coord):
        bins = np.floor(coord).astype(np.int64)
        bins -= bins.min()
        prof = np.zeros(bins.max() + 1)
        np.maximum.at(prof, bins, MU)
        return prof.sum()

    return integral(XS * c + YS * s), integral(-XS * s + YS * c)


def simple_search(proj, n_theta=36):
    """The search used for all tables of the submitted paper: coarse grid,
    then ONE bounded refinement around the best grid point."""
    thetas = np.linspace(0, np.pi, n_theta, endpoint=False)
    vals = np.array([proj.r(t) for t in thetas])
    i0 = int(np.argmax(vals))
    step = np.pi / n_theta
    res = minimize_scalar(lambda t: -proj.r(t), bounds=(thetas[i0] - step, thetas[i0] + step),
                          method="bounded")
    best_t, best_v = res.x, -res.fun
    if vals[i0] > best_v:           # never return less than the grid value
        best_t, best_v = thetas[i0], vals[i0]
    return dict(theta=float(best_t % np.pi), E=float(best_v))


def robust_search(proj, n0=36, n_max=288, tau=1e-4, near=0.01, min_sep_deg=5.0):
    """Section 5.6 of the paper: refine EVERY local maximum of the cyclic
    grid sequence, keep the best, double the grid until the gain is <= tau.

    Also returns the 'orientability' information asked for in Review01
    comment 4: all refined local maxima whose value is within `near`
    (relative) of E*, merged when closer than min_sep_deg.  n_near == 1
    means the orientation theta* is well defined.
    """
    n = n0
    prev = None
    passes = 0
    while True:
        passes += 1
        thetas = np.arange(n) * np.pi / n
        vals = np.array([proj.r(t) for t in thetas])
        step = np.pi / n
        peaks = []
        for i in range(n):
            if vals[i] >= vals[i - 1] and vals[i] >= vals[(i + 1) % n]:
                res = minimize_scalar(lambda t: -proj.r(t),
                                      bounds=(thetas[i] - step, thetas[i] + step),
                                      method="bounded", options=dict(xatol=1e-4))
                t, v = res.x, -res.fun
                if vals[i] > v:
                    t, v = thetas[i], vals[i]
                peaks.append((float(v), float(t % np.pi)))
        peaks.sort(reverse=True)
        best_v, best_t = peaks[0]
        if prev is not None and best_v - prev <= tau * best_v:
            break
        if n >= n_max:
            break
        prev = best_v
        n *= 2
    # the digital r(theta) is slightly noisy, so also accept the best value
    # met anywhere during the search
    for t, (wa, wb) in proj._cache.items():
        v = wb / (wa + 1e-12)
        if v > best_v:
            best_v, best_t = float(v), float(t % np.pi)
    peaks = [(best_v, best_t)] + peaks
    # maxima within `near` of the best, merged by angular distance
    near_peaks = []
    for v, t in peaks:
        if v < (1.0 - near) * best_v:
            break
        td = np.degrees(t)
        if all(ang_diff(td, np.degrees(t2)) > min_sep_deg for _, t2 in near_peaks):
            near_peaks.append((v, t))
    return dict(theta=best_t, E=best_v, passes=passes, n_final=n,
                n_near=len(near_peaks),
                near_peaks=[(v, float(np.degrees(t))) for v, t in near_peaks])


# ----------------------------------------------------------------- moment baseline

def moment_descriptor(mu):
    """Membership-weighted second central moments.
    E_mom = sqrt(lambda_max / lambda_min) (equals a/b for an ellipse and
    L/W for a rectangle), angle = direction of the principal (long) axis,
    degrees mod 180, in image coordinates."""
    mu = np.asarray(mu, dtype=np.float64)
    H, W = mu.shape
    col = mu.sum(axis=0)
    row = mu.sum(axis=1)
    M = col.sum()
    x = np.arange(W, dtype=np.float64)
    y = np.arange(H, dtype=np.float64)
    cx = (col * x).sum() / M
    cy = (row * y).sum() / M
    mxx = (col * (x - cx) ** 2).sum() / M
    myy = (row * (y - cy) ** 2).sum() / M
    mxy = ((mu * (y - cy)[:, None]).sum(axis=0) * (x - cx)).sum() / M
    ev = np.linalg.eigvalsh(np.array([[mxx, mxy], [mxy, myy]]))
    ang = 0.5 * np.degrees(np.arctan2(2 * mxy, mxx - myy)) % 180.0
    return dict(E=float(np.sqrt(ev[1] / max(ev[0], 1e-300))), angle=float(ang),
                cx=float(cx), cy=float(cy))


# ----------------------------------------------------------------- crisp MBR with the tie rule

def hull_points_of_mask(mask):
    """Convex hull (float64, h x 2, (x, y)) of the pixel centres of a boolean
    mask.  Only the leftmost and rightmost pixel of every row can be hull
    vertices, so nothing else is passed to cv2.convexHull."""
    rows = np.flatnonzero(mask.any(axis=1))
    if rows.size == 0:
        return np.zeros((0, 2))
    sub = mask[rows]
    left = sub.argmax(axis=1)
    right = sub.shape[1] - 1 - sub[:, ::-1].argmax(axis=1)
    pts = np.concatenate([np.column_stack([left, rows]), np.column_stack([right, rows])])
    hull = cv2.convexHull(pts.astype(np.int32))
    return hull.reshape(-1, 2).astype(np.float64)


def mbr_calipers(hull, tie_tol=1e-6):
    """Minimum-area bounding rectangle of a convex polygon by exhaustive
    rotating calipers (one candidate per hull edge, Freeman--Shapira).

    Tie rule of the paper (text before Definition 2): among all rectangles
    whose area is within tie_tol (relative) of the minimum, take the one
    with the LARGEST aspect ratio.  cv2.minAreaRect does not do this.

    Returns None for fewer than 2 distinct points, otherwise a dict with
    long, short, angle (long axis, degrees mod 180), area and n_ties.
    A degenerate (collinear) hull gives short == 0.
    """
    h = len(hull)
    if h < 2:
        return None
    if h == 2:
        d = hull[1] - hull[0]
        L = float(np.hypot(*d))
        if L == 0:
            return None
        return dict(long=L, short=0.0, angle=float(np.degrees(np.arctan2(d[1], d[0])) % 180.0),
                    area=0.0, n_ties=1)
    e = np.roll(hull, -1, axis=0) - hull
    ln = np.hypot(e[:, 0], e[:, 1])
    keep = ln > 0
    u = e[keep] / ln[keep, None]                       # edge directions
    v = np.column_stack([-u[:, 1], u[:, 0]])           # normals
    pu = hull @ u.T
    pv = hull @ v.T
    eu = pu.max(axis=0) - pu.min(axis=0)
    ev = pv.max(axis=0) - pv.min(axis=0)
    area = eu * ev
    amin = area.min()
    cand = np.flatnonzero(area <= amin * (1.0 + tie_tol) + 1e-12)
    lo = np.minimum(eu[cand], ev[cand])
    hi = np.maximum(eu[cand], ev[cand])
    j = int(np.argmax(hi / np.maximum(lo, 1e-300)))
    i = cand[j]
    if eu[i] >= ev[i]:
        ang = np.degrees(np.arctan2(u[i, 1], u[i, 0])) % 180.0
    else:
        ang = np.degrees(np.arctan2(v[i, 1], v[i, 0])) % 180.0
    return dict(long=float(hi[j]), short=float(lo[j]), angle=float(ang),
                area=float(amin), n_ties=int(len(cand)))


def mbr_cv2(hull):
    """cv2.minAreaRect on the same hull (the paper's implementation), as
    (long, short, long-axis angle) or None."""
    if len(hull) < 2:
        return None
    rect = cv2.minAreaRect(hull.astype(np.float32))
    box = cv2.boxPoints(rect)
    e0, e1 = box[1] - box[0], box[2] - box[1]
    l0, l1 = float(np.hypot(*e0)), float(np.hypot(*e1))
    if l0 >= l1:
        return l0, l1, float(np.degrees(np.arctan2(e0[1], e0[0])) % 180.0)
    return l1, l0, float(np.degrees(np.arctan2(e1[1], e1[0])) % 180.0)


# ----------------------------------------------------------------- fuzzy MBR

def _crop(levels):
    ys, xs = np.nonzero(levels)
    if ys.size == 0:
        return levels, 0, 0
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    return levels[y0:y1, x0:x1], x0, y0


def fuzzy_mbr(levels, tie_tol=1e-6, level_step=1, with_cv2=False):
    """MBR elongation of a digital fuzzy set (Definition 2 of the paper),
    integrated over the alpha-cuts k = 1 .. height (so a non-normal image,
    max grey < 255, needs no special treatment: comment 2b).

    E_MBR        sum(l_k) / sum(s_k) over the cuts with s_k > 0 (paper rule)
    E_MBR_strict sum(l_k) over ALL non-empty cuts / sum(s_k): the literal
                 ratio of integrals, where a degenerate cut (s_k = 0) still
                 contributes its length to the numerator
    E_tilde      mean of l_k / s_k over the cuts with s_k > 0   (Remark 2)
    angle        circular mean (mod 180) of the long-axis angles
    R            resultant length of that circular mean in [0,1];
                 R near 0 means the mean orientation is not meaningful
    E_MBR_tie1   the same as E_MBR but with ties accepted within 1 % of the
                 minimum area (sensitivity of the tie rule)
    E_MBR_cv2    with cv2.minAreaRect instead of the calipers (only when
                 with_cv2=True)
    """
    lv, _, _ = _crop(levels)
    height = int(lv.max()) if lv.size else 0
    L, S, A, L_all = [], [], [], []
    L1, S1 = [], []
    Lc, Sc = [], []
    n_ties_max = 1
    for k in range(1, height + 1, level_step):
        hull = hull_points_of_mask(lv >= k)
        r = mbr_calipers(hull, tie_tol)
        if r is None:
            continue                      # single pixel: no rectangle
        L_all.append(r["long"])
        if r["short"] <= 0:
            continue                      # degenerate cut (collinear pixels)
        L.append(r["long"]); S.append(r["short"]); A.append(r["angle"])
        n_ties_max = max(n_ties_max, r["n_ties"])
        r1 = mbr_calipers(hull, 0.01)
        L1.append(r1["long"]); S1.append(r1["short"])
        if with_cv2:
            c = mbr_cv2(hull)
            if c is not None and c[1] > 0:
                Lc.append(c[0]); Sc.append(c[1])
    if not L:
        return None
    L, S, A = np.asarray(L), np.asarray(S), np.radians(2 * np.asarray(A))
    C, Sn = np.cos(A).mean(), np.sin(A).mean()
    out = dict(E_MBR=float(L.sum() / S.sum()),
               E_MBR_strict=float(np.sum(L_all) / S.sum()),
               E_tilde=float((L / S).mean()),
               angle=float(np.degrees(np.arctan2(Sn, C)) / 2.0 % 180.0),
               R=float(np.hypot(C, Sn)),
               E_MBR_tie1=float(np.sum(L1) / np.sum(S1)),
               mean_long=float(L.mean()), mean_short=float(S.mean()),
               n_used=int(len(L)), n_degenerate=int(len(L_all) - len(L)),
               height=height, n_ties_max=int(n_ties_max))
    if with_cv2 and Lc:
        out["E_MBR_cv2"] = float(np.sum(Lc) / np.sum(Sc))
    return out


def crisp_mbr(mask, tie_tol=1e-6):
    """Classical MBR aspect ratio of one crisp set (with the tie rule)."""
    r = mbr_calipers(hull_points_of_mask(mask), tie_tol)
    if r is None or r["short"] <= 0:
        return None
    return dict(E=r["long"] / r["short"], angle=r["angle"], n_ties=r["n_ties"])


def open3(levels):
    """Grey-level 3x3 opening.  It commutes with thresholding, so it is the
    3x3 binary opening of EVERY alpha-cut: the cheapest standard way to
    delete isolated stray pixels before an MBR (comment 3)."""
    return cv2.morphologyEx(levels, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))


# ----------------------------------------------------------------- hull-based widths (comment 4)

def hull_width_curve(levels, thetas, level_step=1, footprint=True):
    """w_a(mu) for all angles in `thetas` at once, from convex hulls.

    Lemma 1: w_a(mu) = integral of w_a(mu^alpha).  The projection of an
    alpha-cut is the union of the projections of its connected components,
    and the projection of a connected component equals the projection of
    its convex hull.  So for every grey level we take the hull of every
    8-connected component, project its vertices on all directions (one
    matrix product), and measure the union of the resulting intervals.

    footprint=True treats a pixel as a unit square: every interval is
    widened by |cos| + |sin|, the width of the square.  This is the exact
    projection length of the union of pixel squares.  footprint=False
    uses pixel centres only.

    Returns (w_a, w_b) as arrays over thetas, in membership units
    (sum over levels / 255).
    """
    thetas = np.asarray(thetas, dtype=np.float64)
    c, s = np.cos(thetas), np.sin(thetas)
    Aa = np.vstack([c, s])            # 2 x n : projection on a(theta)
    Ab = np.vstack([-s, c])           # 2 x n : projection on b(theta)
    half = 0.5 * (np.abs(c) + np.abs(s)) if footprint else np.zeros_like(c)
    lv, _, _ = _crop(levels)
    height = int(lv.max()) if lv.size else 0
    wa = np.zeros(len(thetas))
    wb = np.zeros(len(thetas))

    def union_len(lo, hi):
        # lo, hi: (n_comp, n_theta); union length of the intervals per column
        if lo.shape[0] == 1:
            return (hi - lo)[0]
        order = np.argsort(lo, axis=0)
        lo = np.take_along_axis(lo, order, axis=0)
        hi = np.take_along_axis(hi, order, axis=0)
        total = np.zeros(lo.shape[1])
        cur_lo, cur_hi = lo[0].copy(), hi[0].copy()
        for i in range(1, lo.shape[0]):
            new = lo[i] > cur_hi
            total += np.where(new, cur_hi - cur_lo, 0.0)
            cur_lo = np.where(new, lo[i], cur_lo)
            cur_hi = np.where(new, hi[i], np.maximum(cur_hi, hi[i]))
        return total + (cur_hi - cur_lo)

    for k in range(1, height + 1, level_step):
        mask = (lv >= k).astype(np.uint8)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            continue
        pts_list = [cv2.convexHull(cn).reshape(-1, 2).astype(np.float64) for cn in contours]
        for A, acc in ((Aa, wa), (Ab, wb)):
            lo = np.empty((len(pts_list), len(thetas)))
            hi = np.empty_like(lo)
            for i, p in enumerate(pts_list):
                pr = p @ A
                lo[i] = pr.min(axis=0) - half
                hi[i] = pr.max(axis=0) + half
            acc += union_len(lo, hi)
    scale = level_step / 255.0
    return wa * scale, wb * scale


def hull_search(levels, n_theta=720, level_step=1, footprint=True):
    """theta* and E* from the hull-based width curve on a dense grid, with
    a parabolic refinement of the best grid point."""
    thetas = np.arange(n_theta) * np.pi / n_theta
    wa, wb = hull_width_curve(levels, thetas, level_step, footprint)
    r = wb / wa
    i = int(np.argmax(r))
    y0, y1, y2 = r[i - 1], r[i], r[(i + 1) % n_theta]
    den = y0 - 2 * y1 + y2
    off = 0.5 * (y0 - y2) / den if den < 0 else 0.0
    off = float(np.clip(off, -0.5, 0.5))
    E = float(y1 - 0.25 * (y0 - y2) * off)
    return dict(theta=float((thetas[i] + off * np.pi / n_theta) % np.pi), E=E,
                thetas=thetas, r=r)


# ----------------------------------------------------------------- connectivity of the cuts

def cut_components(levels, ks=None):
    """Number of 8-connected components of the alpha-cuts at grey levels ks
    (default: 16 levels spread over 1..height).  Used for comment 2(d):
    w_a(K) is smaller than the Feret width only for a DISCONNECTED cut."""
    height = int(levels.max())
    if ks is None:
        ks = sorted(set(int(k) for k in np.linspace(1, height, 16)))
    out = {}
    for k in ks:
        n, _ = cv2.connectedComponents((levels >= k).astype(np.uint8), connectivity=8)
        out[int(k)] = int(n - 1)
    return out


def solidity(mask):
    """area / convex-hull area of a crisp set (1 for a convex set)."""
    area = float(mask.sum())
    hull = hull_points_of_mask(mask)
    if len(hull) < 3:
        return 1.0
    x, y = hull[:, 0], hull[:, 1]
    ha = 0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))
    # pixel-centre hull area + boundary correction (Pick-like): compare
    # like with like by adding half the hull perimeter and 1
    per = np.hypot(*(np.roll(hull, -1, axis=0) - hull).T).sum()
    return float(min(1.0, area / (ha + 0.5 * per + 1.0)))


# ----------------------------------------------------------------- everything for one image

def describe(mu, search="robust", with_cv2=True, with_components=False, mbr_open=False):
    """All descriptors of one membership image, as a flat dict.

    Angles are long-axis angles in degrees mod 180:
      proj_axis  = theta* + 90,  mbr_axis = mean-MBR orientation,
      mom_axis   = principal axis of the second moments.
    """
    levels = to_levels(mu)
    proj = Projector(levels.astype(np.float64) / 255.0)
    res = robust_search(proj) if search == "robust" else simple_search(proj)
    out = dict(E_star=res["E"], theta_star=float(np.degrees(res["theta"])),
               proj_axis=float((np.degrees(res["theta"]) + 90.0) % 180.0),
               n_eval=proj.n_eval, height=int(levels.max()))
    if search == "robust":
        out["n_near"] = res["n_near"]
        out["near_peaks"] = res["near_peaks"]
        out["passes"] = res["passes"]
    fm = fuzzy_mbr(levels, with_cv2=with_cv2)
    if fm is not None:
        out.update(E_MBR=fm["E_MBR"], E_MBR_strict=fm["E_MBR_strict"], E_tilde=fm["E_tilde"],
                   mbr_axis=fm["angle"], mbr_R=fm["R"], E_MBR_tie1=fm["E_MBR_tie1"],
                   n_cuts=fm["n_used"], n_degenerate=fm["n_degenerate"],
                   n_ties_max=fm["n_ties_max"])
        if "E_MBR_cv2" in fm:
            out["E_MBR_cv2"] = fm["E_MBR_cv2"]
        out["axis_diff_proj_mbr"] = ang_diff(out["proj_axis"], fm["angle"])
    if mbr_open:
        fo = fuzzy_mbr(open3(levels))
        if fo is not None:
            out["E_MBR_open"] = fo["E_MBR"]
            out["E_tilde_open"] = fo["E_tilde"]
    mo = moment_descriptor(levels.astype(np.float64))
    out.update(E_mom=mo["E"], mom_axis=mo["angle"],
               axis_diff_proj_mom=ang_diff(out["proj_axis"], mo["angle"]))
    if fm is not None:
        out["axis_diff_mbr_mom"] = ang_diff(fm["angle"], mo["angle"])
    if with_components:
        out["components"] = cut_components(levels)
    return out
