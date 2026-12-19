# r2_x2_digitisation.py -- X2 (and the rotation part of X4): digitisation error of the
# footprint descriptors on fuzzy shapes with homothetic alpha-cuts and known exact values,
# over sizes, rotations and random sub-pixel translations.
# Fuzzy set: mu = clip(2 (1 - g_K), 0, 1) with g_K the gauge of K (as in review01), sampled at
# the pixel centres.  Theorem 1: E(mu) = E(K), E_MBR(mu) = MBR(K).
# Output: out/x2.csv, out/x2_summary.txt
import os, sys, csv, time
import numpy as np
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from r2_core import *
from r1_invariance import gauge_fn, EXACT, CUT

SIZES = [64, 128, 256, 512]
ROTS = list(range(0, 180, 15))
NSHIFT = 3
EXACT = dict(EXACT)
EXACT["circle"] = (1.0, 1.0, 1.0, [], False)


def gauge(name):
    if name == "circle":
        return (lambda x, y: np.hypot(x, y)), 1.0
    return gauge_fn(name)


def render(name, size, rot_deg, dx, dy):
    g, rad = gauge(name)
    scale = 0.42 * size / rad
    c = (size - 1) / 2.0
    yy, xx = np.mgrid[:size, :size]
    X, Y = (xx - c - dx) / scale, (yy - c - dy) / scale
    r = np.radians(rot_deg)
    xs, ys = X * np.cos(r) + Y * np.sin(r), -X * np.sin(r) + Y * np.cos(r)
    return np.clip(2.0 * (1.0 - g(xs, ys)), 0.0, 1.0)


def task(args):
    name, size, rot, k = args
    rng = np.random.default_rng(1000 * size + 10 * rot + k)
    dx, dy = rng.random(2)
    mu = render(name, size, rot, dx, dy)
    t0 = time.time()
    d = describe(mu, exact=True, with_rosin=False)
    E, MBR, MOM, axes, mbr_def = EXACT[name]
    err = lambda a: min(ang_diff(a, rot + x) for x in axes) if axes else float("nan")
    return dict(shape=name, size=size, rot=rot, dx=dx, dy=dy, E_exact=E, MBR_exact=MBR,
                E=d["E"], E_MBR=d["E_MBR"], E_MBR_tilde=d["E_MBR_tilde"], E_D3=d["E_D3"], E_mom=d["E_mom"],
                proj_axis_err=err(d["proj_axis"]), mbr_axis_err=err(d["mbr_axis"]) if mbr_def else float("nan"),
                mom_axis_err=err(d["mom_axis"]) if name in ("ellipse", "rectangle", "cut_square") else float("nan"),
                n_near=d["n_near"], gap=d["gap"], mbr_R=d["mbr_R"], seconds=time.time() - t0)


if __name__ == "__main__":
    out = os.path.join(HERE, "out"); os.makedirs(out, exist_ok=True)
    jobs = [(n, s, r, k) for n in ["ellipse", "rectangle", "triangle", "cut_square", "circle"]
            for s in SIZES for r in ROTS for k in range(NSHIFT)]
    with Pool(int(os.environ.get("R2_NPROC", "4"))) as p:
        rows = p.map(task, jobs, chunksize=4)
    with open(os.path.join(out, "x2.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    L = ["relative error in % : mean (max |.|) over 12 rotations x 3 sub-pixel shifts; axis errors in degrees: mean (max)"]
    for n in ["ellipse", "rectangle", "triangle", "cut_square", "circle"]:
        for s in SIZES:
            R = [r for r in rows if r["shape"] == n and r["size"] == s]
            e = np.array([100 * (r["E"] / r["E_exact"] - 1) for r in R])
            m = np.array([100 * (r["E_MBR"] / r["MBR_exact"] - 1) for r in R])
            pa = np.array([r["proj_axis_err"] for r in R]); ma = np.array([r["mbr_axis_err"] for r in R])
            nn = np.array([r["n_near"] for r in R])
            L.append(f"{n:11s} {s:5d} | E {e.mean():+.3f} ({np.abs(e).max():.3f}) | E_MBR {m.mean():+.3f} ({np.abs(m).max():.3f})"
                     f" | proj axis {np.nanmean(pa) if not np.isnan(pa).all() else float('nan'):.2f} ({np.nanmax(pa) if not np.isnan(pa).all() else float('nan'):.2f})"
                     f" | MBR axis {np.nanmean(ma) if not np.isnan(ma).all() else float('nan'):.2f} ({np.nanmax(ma) if not np.isnan(ma).all() else float('nan'):.2f})"
                     f" | n_near {nn.min()}-{nn.max()} | E_MBR<=E in {np.mean([r['E_MBR'] <= r['E'] + 1e-12 for r in R])*100:.0f}%")
    open(os.path.join(out, "x2_summary.txt"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))
