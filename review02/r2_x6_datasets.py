# r2_x6_datasets.py -- X6: the descriptors on public data.
#   mpeg7  : MPEG-7 CE-Shape-1, all 1402 shapes, binarised at 0.5, padded 8 px and blurred
#            with a Gaussian of sigma = 2 px, so that every shape is a fuzzy set
#   leaves : the 75 leaf scans in ../leaves (one species of the Swedish leaf data set)
# No classification.  Reported: distributions of the descriptors and of their
# differences, orientation agreement, and the within-class spread for MPEG-7.
# Output: out/x6_<kind>.csv, out/x6_<kind>_summary.txt
import os, sys, csv, glob, re, time
import numpy as np
import cv2
from PIL import Image
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from r2_core import *
from r1_core import background_is_white


def load_mpeg7(path):
    g = np.array(Image.open(path).convert("L"), dtype=np.float64) / 255.0
    if background_is_white(g, bw=2):
        g = 1.0 - g
    g = np.pad((g >= 0.5).astype(np.float32), 8)
    return np.clip(cv2.GaussianBlur(g, (0, 0), 2.0), 0, 1).astype(np.float64)


def task(args):
    kind, path = args
    try:
        mu = load_mpeg7(path) if kind == "mpeg7" else load_mu(path)
        t0 = time.time()
        d = describe(mu, exact=False, with_rosin=False)
        name = os.path.basename(path)
        row = dict(file=name, cls=re.sub(r"[-_]?\d+\.\w+$", "", name), H=mu.shape[0], W=mu.shape[1])
        for k in ("E", "proj_axis", "n_near", "gap", "E_MBR", "E_MBR_tilde", "mbr_axis", "mbr_R", "E_D3", "d3_axis",
                  "E_mom", "mom_axis"):
            row[k] = d[k]
        row["seconds"] = time.time() - t0
        return row
    except Exception as e:
        return dict(file=os.path.basename(path), error=repr(e))


def summary(kind, rows):
    f = lambda k: np.array([float(r[k]) for r in rows])
    E, M, D3, Mo, Mt = f("E"), f("E_MBR"), f("E_D3"), f("E_mom"), f("E_MBR_tilde")
    L = [f"{kind}: {len(rows)} images, total {f('seconds').sum():.0f} s"]
    pct = lambda x: f"median {np.median(x):.4f}  [5%: {np.percentile(x, 5):.4f}, 95%: {np.percentile(x, 95):.4f}]"
    for n, x in (("E", E), ("E_MBR", M), ("E~_MBR", Mt), ("[3]", D3), ("moments", Mo)):
        L.append(f"  {n:8s} {pct(x)}")
    L.append(f"  E_MBR > E in {np.mean(M > E) * 100:.1f}% of the images; E_MBR > 1.01 E in {np.mean(M > 1.01 * E) * 100:.1f}%")
    L.append(f"  [3] > E in {np.mean(D3 > E) * 100:.1f}%;  relative difference (E_MBR - E)/E: {pct((M - E) / E)}")
    ok = (f("n_near") == 1) & (f("mbr_R") >= 0.5) & (M >= 1.01)
    for a, b in (("proj_axis", "mbr_axis"), ("proj_axis", "mom_axis"), ("mbr_axis", "mom_axis"), ("proj_axis", "d3_axis")):
        dd = np.array([ang_diff(r[a], r[b]) for r in rows])[ok]
        L.append(f"  axis {a} vs {b} (orientation defined: {ok.sum()} images): median {np.median(dd):.1f} deg, "
                 f"within 5 deg {np.mean(dd <= 5) * 100:.0f}%, > 30 deg {np.mean(dd > 30) * 100:.0f}%")
    L.append(f"  n_near > 1 (no unique orientation) in {np.mean(f('n_near') > 1) * 100:.1f}% of the images")
    if kind == "mpeg7":
        classes = sorted(set(r["cls"] for r in rows))
        for n, key in (("E", "E"), ("E_MBR", "E_MBR"), ("[3]", "E_D3"), ("moments", "E_mom")):
            cv = [np.std([r[key] for r in rows if r["cls"] == c]) / np.mean([r[key] for r in rows if r["cls"] == c])
                  for c in classes]
            allv = f(key)
            L.append(f"  within-class coefficient of variation of {n:8s}: median {np.median(cv):.3f} "
                     f"(whole set {np.std(allv) / np.mean(allv):.3f})")
    return L


if __name__ == "__main__":
    kind = sys.argv[1]
    out = os.path.join(HERE, "out"); os.makedirs(out, exist_ok=True)
    paths = sorted(glob.glob(os.path.join(ROOT, "MPEG-7", "*.gif"))) if kind == "mpeg7" else \
        sorted(glob.glob(os.path.join(ROOT, "leaves", "*.tif")))
    # the CE-Shape-1 archive also holds two overview images that are not shapes
    paths = [q for q in paths if os.path.basename(q) not in ("confusions.gif", "shapedata.gif")]
    with Pool(int(os.environ.get("R2_NPROC", "4"))) as p:
        rows = p.map(task, [(kind, q) for q in paths], chunksize=2)
    bad = [r for r in rows if "error" in r]
    rows = [r for r in rows if "error" not in r]
    with open(os.path.join(out, f"x6_{kind}.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    L = summary(kind, rows) + [f"  failed: {len(bad)} {bad[:3]}"]
    open(os.path.join(out, f"x6_{kind}_summary.txt"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))
