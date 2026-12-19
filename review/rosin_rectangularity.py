"""
Rosin robust bounding-rectangle rectangularity  (R_R)
=====================================================

Implements the "robust" rectangularity of

    P. L. Rosin, "Measuring shape: ellipticity, rectangularity, and
    triangularity", Machine Vision and Applications 14:172-184 (2003), sec. 3.3
    (see also P. L. Rosin, "Measuring rectangularity", MVA 11:191-196, 1999).

Idea
----
The classical minimum-bounding-rectangle (MBR) rectangularity

        R1 = area(S) / area(MBR)                                     (3.1)

is fragile: a single stray pixel far from the shape blows up the MBR and
collapses R1.  Rosin's robust variant instead *fits* an oriented rectangle R,
described by five parameters (cx, cy, w, h, theta), by directly optimising the
region/rectangle area overlap.  A far outlier is now simply left outside the
rectangle, because enlarging R to swallow it costs more union area than it
gains in intersection.  We report

        R_R = max_R  A(S n R) / A(S u R)      (Jaccard / IoU)        (3.3)

which lies in (0, 1] and equals 1 iff S is exactly a rectangle.  Rosin used
Powell's method for the maximisation; any derivative-free local optimiser works
(we default to Powell to match the paper, with a short orientation multi-start
to avoid the shallow local optima that the pixelised objective can create;
Nelder-Mead is available via `method=`).

Fuzzy-set extension (future work)
---------------------------------
Everything below is written so that the crisp case is the special case mu in
{0,1} of a fuzzy membership mu_S in [0,1].  The overlap is computed as

        A(S n R) = sum_x  T(mu_S(x), mu_R(x))          (t-norm)
        A(S u R) = sum_x  S(mu_S(x), mu_R(x))          (t-conorm)

with (T, S) = (min, max) by default, or the (product, probabilistic-sum) pair.
To go fuzzy you only change `to_membership` (map grey levels -> mu_S in [0,1])
and, if you like, use an anti-aliased rectangle membership (`supersample>1`).
Nothing in the optimiser or the overlap needs to change.

Requires: numpy, opencv-python (cv2), scipy.
"""

from __future__ import annotations
import numpy as np
import cv2
from scipy.optimize import minimize


# --------------------------------------------------------------------------- #
#  1.  Loading and "crispening" (grey -> binary)                              #
# --------------------------------------------------------------------------- #
def load_grayscale(path: str) -> np.ndarray:
    """
    Load an image as a single-channel uint8 array, robustly.

    Handles formats/quirks common in the Swedish-leaf TIFFs and elsewhere:
    OpenCV failures (falls back to tifffile, then PIL), 16-bit or float depth
    (rescaled to 0..255), and RGB/RGBA/palette input (collapsed to luminance).
    """
    img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if img is None:                                   # cv2 could not decode it
        try:
            import tifffile
            img = tifffile.imread(path)
        except Exception:
            from PIL import Image
            img = np.asarray(Image.open(path))
    if img is None:
        raise FileNotFoundError(f"Could not read image: {path}")

    img = np.asarray(img)
    if img.ndim == 3:                                 # collapse colour/alpha
        img = img[..., :3].astype(np.float64).mean(axis=2)
    if img.dtype != np.uint8:                         # normalise depth -> uint8
        img = img.astype(np.float64)
        mn, mx = float(img.min()), float(img.max())
        img = (np.zeros_like(img) if mx <= mn else (img - mn) / (mx - mn) * 255.0)
        img = img.astype(np.uint8)
    return np.ascontiguousarray(img, dtype=np.uint8)


def crispen(gray: np.ndarray,
            method: str = "otsu",
            thresh: int = 127,
            invert="auto",
            fill_holes: bool = True,
            keep_largest: bool = True) -> np.ndarray:
    """
    Convert a grayscale image to a crisp (binary) foreground mask.

    Parameters
    ----------
    method      : 'otsu' (automatic) or 'fixed' (use `thresh`).
    invert      : True / False, or 'auto' (default). 'auto' inspects the image
                  border and flips so that the border is treated as background.
                  This makes the code work on BOTH white-on-black shapes
                  (MPEG-7) and dark-on-light scans (Swedish leaves) with no
                  per-dataset flag. Pass True/False to force it.
    fill_holes  : morphologically fill interior holes (done AFTER polarity is
                  fixed, so it never swallows a dark object).
    keep_largest: keep only the largest connected component.

    Returns
    -------
    uint8 mask with values {0, 255}.
    """
    if method == "otsu":
        _, binary = cv2.threshold(gray, 0, 255,
                                  cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    elif method == "fixed":
        _, binary = cv2.threshold(gray, thresh, 255, cv2.THRESH_BINARY)
    else:
        raise ValueError("method must be 'otsu' or 'fixed'")

    # ---- decide polarity BEFORE hole-filling ----
    if invert == "auto":
        b = binary
        border = np.concatenate([b[0, :], b[-1, :], b[:, 0], b[:, -1]])
        # if the border is mostly foreground, the object is the *other* class
        do_invert = border.mean() > 127.5
    else:
        do_invert = bool(invert)
    if do_invert:
        binary = cv2.bitwise_not(binary)

    if fill_holes:
        h, w = binary.shape
        ff = binary.copy()
        mask = np.zeros((h + 2, w + 2), np.uint8)
        cv2.floodFill(ff, mask, (0, 0), 255)
        binary = binary | cv2.bitwise_not(ff)

    if keep_largest:
        n, labels, stats, _ = cv2.connectedComponentsWithStats(binary, 8)
        if n > 1:
            biggest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
            binary = np.where(labels == biggest, 255, 0).astype(np.uint8)

    if (binary > 0).mean() > 0.98:
        raise ValueError(
            "foreground fills ~the whole frame -- polarity is probably wrong; "
            "pass invert=True/False explicitly.")
    return binary


def to_membership(image: np.ndarray, mode: str = "crisp",
                  invert="auto", k: float = 0.05) -> np.ndarray:
    """
    Map an image to a fuzzy membership array mu_S in [0, 1] (float64).

    IMPORTANT: for the fuzzy modes feed the GRAYSCALE image, not the {0,255}
    mask -- a mask is already binary, so mode='linear' on it just returns
    {0,1} again (no fuzzification).

    mode = 'crisp'   : expects a {0,255} mask -> {0.0, 1.0}.
    mode = 'linear'  : intensity ramp; OBJECT -> high membership.
                       bright object: g/255 ;  dark object: (255-g)/255.
    mode = 'sigmoid' : soft threshold about the Otsu level t,
                       mu = 1/(1+exp(-k*s)) with s = (g-t) for a bright object
                       or (t-g) for a dark object. Background ~0, object ~1,
                       with a fuzzy transition band whose width ~ 1/k. This is
                       the recommended fuzzification (background stays near 0).

    invert : 'auto' | True | False -- object polarity used by the fuzzy modes so
             that the OBJECT gets high membership. 'auto' calls the image border
             background (bright border => dark object). Ignored by 'crisp'.
    """
    g = image.astype(np.float64)
    if mode == "crisp":
        return (g > 127).astype(np.float64)

    # object polarity (bright vs dark object)
    t, _ = cv2.threshold(np.clip(g, 0, 255).astype(np.uint8), 0, 255,
                         cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    if invert == "auto":
        border = np.concatenate([g[0, :], g[-1, :], g[:, 0], g[:, -1]])
        object_is_dark = float(np.median(border)) > t     # bright bg -> dark obj
    else:
        object_is_dark = bool(invert)

    if mode == "linear":
        mu = (255.0 - g) / 255.0 if object_is_dark else g / 255.0
        return np.clip(mu, 0.0, 1.0)
    if mode == "sigmoid":
        s = (t - g) if object_is_dark else (g - t)
        return 1.0 / (1.0 + np.exp(-k * s))
    raise ValueError("mode must be 'crisp', 'linear' or 'sigmoid'")


def fuzzify(gray: np.ndarray, mask: np.ndarray, mode: str = "sigmoid",
            invert="auto", k: float = 0.05, gate: bool = True,
            gate_dilate: int = 3) -> np.ndarray:
    """
    Build a fuzzy region membership from the GRAYSCALE image.

    If `gate`, the graded membership is multiplied by the crisp mask dilated by
    `gate_dilate` px, which keeps the soft boundary band but zeroes distant
    background and other blobs so they cannot inflate the union. Set gate=False
    to see the raw whole-image membership.
    """
    mu = to_membership(gray, mode=mode, invert=invert, k=k)
    if gate and mask is not None:
        g = cv2.dilate(mask, np.ones((2 * gate_dilate + 1,) * 2, np.uint8))
        mu = mu * (g > 0)
    return mu


# --------------------------------------------------------------------------- #
#  2.  Rectangle rasterisation and membership-based overlap                    #
# --------------------------------------------------------------------------- #
def rectangle_membership(params, shape, supersample: int = 1) -> np.ndarray:
    """
    Rasterise the oriented rectangle (cx, cy, w, h, theta_deg) onto a grid of
    the given shape, returning a membership array mu_R in [0, 1].

    supersample = 1 -> crisp {0,1} mask (fast, exact).
    supersample = s -> pixel coverage fraction via s x s subpixel sampling
                       (anti-aliased -> smoother objective, and this is exactly
                       the "fuzzy rectangle" you would use for fuzzy sets).
    """
    cx, cy, w, h, theta = params
    w, h = abs(float(w)), abs(float(h))
    H, W = shape

    if supersample <= 1:
        box = cv2.boxPoints(((cx, cy), (w, h), theta)).astype(np.int32)
        m = np.zeros((H, W), np.uint8)
        cv2.fillConvexPoly(m, box, 1)
        return m.astype(np.float64)

    s = int(supersample)
    big = np.zeros((H * s, W * s), np.uint8)
    box = cv2.boxPoints(((cx * s + (s - 1) / 2.0, cy * s + (s - 1) / 2.0),
                         (w * s, h * s), theta)).astype(np.int32)
    cv2.fillConvexPoly(big, box, 1)
    # average each s x s block -> coverage fraction in [0,1]
    return big.reshape(H, s, W, s).mean(axis=(1, 3)).astype(np.float64)


def overlap(mu_S: np.ndarray, mu_R: np.ndarray, tnorm: str = "min"):
    """
    Fuzzy area overlap between region membership mu_S and rectangle mu_R.

    tnorm = 'min'     : T=min,        S=max                (Zadeh)
    tnorm = 'product' : T=a*b,        S=a+b-a*b            (probabilistic)

    Returns (intersection, union, iou) with iou = intersection/union.
    Crisp masks (values in {0,1}) are just the special case.
    """
    if tnorm == "min":
        inter = np.minimum(mu_S, mu_R).sum()
        union = np.maximum(mu_S, mu_R).sum()
    elif tnorm == "product":
        inter = (mu_S * mu_R).sum()
        union = (mu_S + mu_R - mu_S * mu_R).sum()
    else:
        raise ValueError("tnorm must be 'min' or 'product'")
    iou = inter / union if union > 0 else 0.0
    return inter, union, iou


# --------------------------------------------------------------------------- #
#  3.  Robust rectangularity: fit the rectangle by maximising overlap          #
# --------------------------------------------------------------------------- #
def _roi(mu_S: np.ndarray, pad_frac: float = 0.15):
    """Crop to the foreground bounding box plus a margin (for speed).
    The optimal robust rectangle never needs to extend past this, since any
    rectangle area outside S only enlarges the union."""
    ys, xs = np.nonzero(mu_S > 0)
    if xs.size == 0:
        raise ValueError("empty region")
    x0, x1 = xs.min(), xs.max()
    y0, y1 = ys.min(), ys.max()
    diag = np.hypot(x1 - x0, y1 - y0)
    pad = int(max(20, pad_frac * diag))
    H, W = mu_S.shape
    X0, Y0 = max(0, x0 - pad), max(0, y0 - pad)
    X1, Y1 = min(W, x1 + pad + 1), min(H, y1 + pad + 1)
    return mu_S[Y0:Y1, X0:X1].copy(), (X0, Y0)


def initial_rectangle(mu_S: np.ndarray):
    """Initial guess = classical min-area rectangle of the foreground pixels.
    Returns (cx, cy, w, h, theta_deg) in full-image coordinates."""
    ys, xs = np.nonzero(mu_S > 0)
    pts = np.column_stack([xs, ys]).astype(np.float32)
    (cx, cy), (w, h), ang = cv2.minAreaRect(pts)
    return np.array([cx, cy, w, h, ang], dtype=np.float64)


def fit_robust_rectangle(mu_S: np.ndarray,
                         method: str = "Powell",
                         tnorm: str = "min",
                         supersample: int = 1,
                         smooth_sigma: float = 2.5,
                         theta_restarts=(-12.0, -6.0, 0.0, 6.0, 12.0),
                         maxiter: int = 4000,
                         verbose: bool = False):
    """
    Fit the robust bounding rectangle and return its rectangularity.

    Parameters
    ----------
    mu_S        : region membership in [0,1] (crisp mask -> {0,1} floats).
    method      : local optimiser, 'Powell' (paper) or 'Nelder-Mead'.
    tnorm       : overlap t-norm, 'min' or 'product'.
    supersample : rectangle anti-aliasing (>=1). Accurate but slow; usually
                  unnecessary because `smooth_sigma` handles the plateaus.
    smooth_sigma: Gaussian blur (px) applied ONCE to the region membership to
                  smooth the otherwise piecewise-constant IoU surface. This is
                  what lets Powell/Nelder-Mead converge reliably and cheaply;
                  the reported R_R is still measured on the *crisp* region.
                  Set 0 to disable. (A blurred mask is itself a fuzzy set, so
                  this is a small preview of the fuzzy extension.)
    theta_restarts : orientation offsets (deg) tried around the MBR angle;
                     the IoU surface is multi-modal in theta, so a few restarts
                     make the fit reliable and cheap.

    Returns
    -------
    dict with keys:
        R_R        : robust rectangularity in (0,1]
        rect       : (cx, cy, w, h, theta_deg) in full-image coords
        box        : 4x2 float corner points (x, y)
        R1_mbr     : classical MBR rectangularity area(S)/area(MBR)
        inter,union: overlap areas at the optimum
    """
    sub, (ox, oy) = _roi(mu_S)
    shape = sub.shape

    # smoothed target used ONLY to guide the optimiser (final R_R uses `sub`)
    target = cv2.GaussianBlur(sub, (0, 0), smooth_sigma) \
        if smooth_sigma and smooth_sigma > 0 else sub

    def neg_iou(p):
        cx, cy, w, h, th = p
        if abs(w) < 1.0 or abs(h) < 1.0:      # forbid degenerate rectangles
            return 1.0
        mu_R = rectangle_membership((cx, cy, w, h, th), shape, supersample)
        _, _, iou = overlap(target, mu_R, tnorm)
        return -iou

    # initial guess (in full coords) -> shift into ROI coords
    init_full = initial_rectangle(mu_S)
    init = init_full.copy()
    init[0] -= ox
    init[1] -= oy

    opts = {"maxiter": maxiter, "xtol": 1e-4, "ftol": 1e-6} \
        if method == "Powell" else \
        {"maxiter": maxiter, "xatol": 1e-3, "fatol": 1e-5}

    best = None
    for dth in theta_restarts:
        p0 = init.copy()
        p0[4] += dth
        res = minimize(neg_iou, p0, method=method, options=opts)
        if verbose:
            print(f"  theta0{dth:+.0f}: IoU={-res.fun:.4f} "
                  f"at theta={res.x[4]:.2f}")
        if best is None or res.fun < best.fun:
            best = res

    cx, cy, w, h, th = best.x
    w, h = abs(w), abs(h)

    # final report with a crisp rectangle (supersample=1) for a clean measure
    mu_R = rectangle_membership((cx, cy, w, h, th), shape, supersample=1)
    inter, union, R_R = overlap(sub, mu_R, tnorm)

    # classical MBR rectangularity for comparison
    (_, _), (mw, mh), _ = cv2.minAreaRect(
        np.column_stack(np.nonzero(sub > 0)[::-1]).astype(np.float32))
    area_S = float((sub > 0).sum())
    R1 = area_S / (mw * mh) if mw * mh > 0 else 0.0

    rect_full = np.array([cx + ox, cy + oy, w, h, th])
    box = cv2.boxPoints(((rect_full[0], rect_full[1]), (w, h), th))
    return {"R_R": float(R_R), "rect": rect_full, "box": box,
            "R1_mbr": float(R1), "inter": float(inter), "union": float(union)}


# --------------------------------------------------------------------------- #
#  4.  Convenience: full pipeline + visualisation                              #
# --------------------------------------------------------------------------- #
def robust_rectangularity(image_path: str, membership: str = "crisp",
                          k: float = 0.05, gate: bool = True, **kw):
    """Load -> crispen -> membership -> fit. Returns the fit dict plus 'mask'.

    membership : 'crisp' (default), 'linear', or 'sigmoid'. The fuzzy modes are
                 built from the GRAYSCALE image (polarity-aware) and, if `gate`,
                 restricted to the dilated object mask.
    """
    invert = kw.pop("invert", "auto")
    gray = load_grayscale(image_path)
    mask = crispen(gray,
                   method=kw.pop("thr_method", "otsu"),
                   thresh=kw.pop("thresh", 127),
                   invert=invert,
                   fill_holes=kw.pop("fill_holes", True),
                   keep_largest=kw.pop("keep_largest", True))
    if membership == "crisp":
        mu_S = to_membership(mask, mode="crisp")
    else:
        mu_S = fuzzify(gray, mask, mode=membership, invert=invert,
                       k=k, gate=gate)
    out = fit_robust_rectangle(mu_S, **kw)
    out["mask"] = mask
    out["mu_S"] = mu_S
    return out


def draw_result(gray_or_mask: np.ndarray, out: dict, save_path: str = None):
    """Overlay the fitted robust rectangle (green) and the classical MBR
    (red, dashed-look) on the image; optionally save."""
    if gray_or_mask.ndim == 2:
        vis = cv2.cvtColor(gray_or_mask, cv2.COLOR_GRAY2BGR)
    else:
        vis = gray_or_mask.copy()

    # robust rectangle
    box = out["box"].astype(np.int32)
    cv2.polylines(vis, [box], True, (0, 200, 0), 2)

    # classical MBR for comparison
    ys, xs = np.nonzero(out["mask"] > 0) if "mask" in out \
        else np.nonzero(gray_or_mask > 127)
    pts = np.column_stack([xs, ys]).astype(np.float32)
    mbr = cv2.boxPoints(cv2.minAreaRect(pts)).astype(np.int32)
    cv2.polylines(vis, [mbr], True, (0, 0, 220), 1)

    cv2.putText(vis, f"R_R={out['R_R']:.3f}  R1={out['R1_mbr']:.3f}",
                (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
    if save_path:
        cv2.imwrite(save_path, vis)
    return vis


# --------------------------------------------------------------------------- #
#  5.  Self-test / demo                                                        #
# --------------------------------------------------------------------------- #
def _synthetic(with_outlier=True, size=240):
    """A rotated rectangle plus a thin spur + salt noise: the spur wrecks the
    classical MBR but should barely move the robust rectangle."""
    img = np.zeros((size, size), np.uint8)
    rect = cv2.boxPoints(((110, 120), (150, 80), 25.0)).astype(np.int32)
    cv2.fillConvexPoly(img, rect, 255)
    if with_outlier:
        cv2.line(img, (150, 130), (225, 205), 255, 3)      # thin protrusion
        rng = np.random.default_rng(0)
        for _ in range(6):                                  # a few stray dots
            y, x = rng.integers(10, size - 10, 2)
            cv2.circle(img, (int(x), int(y)), 2, 255, -1)
    return img


if __name__ == "__main__":
    import argparse, sys
    ap = argparse.ArgumentParser(description="Rosin robust rectangularity R_R")
    ap.add_argument("image", nargs="?", help="input image (grayscale)")
    ap.add_argument("--invert", default="auto", choices=["auto", "on", "off"],
                    help="polarity: auto (default), on (dark object), off")
    ap.add_argument("--method", default="Powell",
                    choices=["Powell", "Nelder-Mead"])
    ap.add_argument("--tnorm", default="min", choices=["min", "product"])
    ap.add_argument("--membership", default="crisp",
                    choices=["crisp", "linear", "sigmoid"],
                    help="region membership: crisp mask, or a fuzzy set built "
                         "from the grayscale image (linear / sigmoid)")
    ap.add_argument("--k", type=float, default=0.05,
                    help="sigmoid steepness for --membership sigmoid")
    ap.add_argument("--no-gate", action="store_true",
                    help="do NOT restrict fuzzy membership to the object mask")
    ap.add_argument("--supersample", type=int, default=1)
    ap.add_argument("--smooth-sigma", type=float, default=2.5,
                    help="region blur (px) to smooth the objective; 0 disables")
    ap.add_argument("--out", default="rosin_result.png")
    args = ap.parse_args()

    inv = {"auto": "auto", "on": True, "off": False}[args.invert]
    if args.image:
        gray = load_grayscale(args.image)
        mask = crispen(gray, invert=inv)
    else:
        print("No image given -> running synthetic demo.", file=sys.stderr)
        gray = _synthetic()
        mask = crispen(gray, fill_holes=True)

    if args.membership == "crisp":
        mu_S = to_membership(mask, mode="crisp")
    else:
        mu_S = fuzzify(gray, mask, mode=args.membership, invert=inv,
                       k=args.k, gate=not args.no_gate)
    out = fit_robust_rectangle(mu_S, method=args.method, tnorm=args.tnorm,
                               supersample=args.supersample,
                               smooth_sigma=args.smooth_sigma, verbose=True)
    out["mask"] = mask
    print(f"\nRobust rectangularity  R_R = {out['R_R']:.4f}")
    print(f"Classical MBR ratio    R1  = {out['R1_mbr']:.4f}")
    print(f"fitted rect (cx,cy,w,h,theta_deg) = "
          f"{np.round(out['rect'], 2).tolist()}")
    draw_result(gray, out, args.out)
    print(f"annotated image -> {args.out}")
