# r2_x3_search.py -- X3: accuracy of the angular search against a dense reference.
# Objective: the footprint r(theta) (continuous, pi-periodic).  Reference: 0.1 deg grid
# (1800 angles), then 0.01 deg around the three best grid peaks.
# Compared: simple search (36 angles + one refinement, the submitted paper),
#           adaptive search n0 in {9, 18, 36}, tau in {1e-3, 1e-4}, n_max = 288,
#           hybrid (adaptive on floor widths, footprint refinement), n0 = 36, tau = 1e-4.
# Output: out/x3.csv, out/x3_summary.txt
import os, sys, csv, time
import numpy as np
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from r2_core import *
from r2_x2_digitisation import render


def synth(name):
    if name == "circle":
        return render("circle", 512, 0, 0.3, 0.6)
    if name == "equilateral triangle":
        return render("triangle", 512, 10, 0.3, 0.6)
    if name == "rectangle 1.02:1":
        m = np.zeros((512, 512)); m[150:354, 148:356] = 1.0          # 208 x 204 px
        return m
    if name == "thin rectangle 20:1 at 17 deg":
        yy, xx = np.mgrid[:512, :512].astype(float)
        r = np.radians(17); x, y = xx - 255.5, yy - 255.5
        u, v = x * np.cos(r) + y * np.sin(r), -x * np.sin(r) + y * np.cos(r)
        return ((np.abs(u) <= 200) & (np.abs(v) <= 10)).astype(float)
    raise ValueError(name)


ITEMS = [("file", "test/exp_ell_bw.png", "Gaussian-ramp ellipse"), ("file", "test/fuzzy_rectangle.png", "fuzzy rectangle"),
         ("file", "test/l14nr001.tif", "leaf photograph"), ("file", "test/fuzzy_hexagon_bw.png", "fuzzy cut square"),
         ("file", "test/double_fuzzy_hexagon_bw.png", "double fuzzy cut square"), ("file", "test/mri_scan.png", "MRI slice"),
         ("synth", "circle", "circle"), ("synth", "equilateral triangle", "equilateral triangle"),
         ("synth", "rectangle 1.02:1", "rectangle 1.02:1"),
         ("synth", "thin rectangle 20:1 at 17 deg", "thin rectangle 20:1")]


def task(item):
    kind, src, name = item
    mu = load_mu(os.path.join(ROOT, src)) if kind == "file" else synth(src)
    m = to_levels(mu).astype(np.float64) / 255.0
    t0 = time.time(); ref = dense_reference(m); t_ref = time.time() - t0
    refpeaks = [t for v, t in ref["peaks"] if v >= 0.99 * ref["E"]] or [ref["theta"]]
    rows = []

    def rec(method, res, secs):
        ae = min(ang_diff(np.degrees(res["theta"]), np.degrees(t)) for t in refpeaks)
        rows.append(dict(image=name, method=method, E_ref=ref["E"], theta_ref=ref["theta_deg"], E=res["E"],
                         rel_err=(ref["E"] - res["E"]) / ref["E"], angle_err=ae, n_eval=res["n_eval"], seconds=secs,
                         ref_seconds=t_ref, n_ref_max_within_1pct=len(refpeaks)))
    fp = FootprintProjector(m); t0 = time.time(); r = simple_search(fp, 36); rec("simple 36", r, time.time() - t0)
    for n0 in (9, 18, 36):
        for tau in (1e-3, 1e-4):
            fp = FootprintProjector(m); t0 = time.time()
            r = adaptive_search(fp, n0=n0, n_max=288, tau=tau)
            rec(f"adaptive n0={n0} tau={tau:g}", r, time.time() - t0)
    t0 = time.time(); r = search(m, exact=False)
    rec("hybrid n0=36 tau=1e-4", dict(E=r["E"], theta=r["theta"], n_eval=r["n_eval"]), time.time() - t0)
    return rows


if __name__ == "__main__":
    out = os.path.join(HERE, "out"); os.makedirs(out, exist_ok=True)
    with Pool(int(os.environ.get("R2_NPROC", "4"))) as p:
        rows = [r for rs in p.map(task, ITEMS, chunksize=1) for r in rs]
    with open(os.path.join(out, "x3.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    L = []
    for meth in sorted(set(r["method"] for r in rows), key=lambda s: (s.split()[0], s)):
        R = [r for r in rows if r["method"] == meth]
        re_ = np.array([r["rel_err"] for r in R]); ae = np.array([r["angle_err"] for r in R])
        ne = np.array([r["n_eval"] for r in R]); se = np.array([r["seconds"] for r in R])
        worst = R[int(np.argmax(re_))]["image"]
        L.append(f"{meth:24s} max rel err {re_.max():.2e} (worst: {worst}) | mean {re_.mean():.2e} | "
                 f"max angle err {ae.max():.3f} deg | evals median {np.median(ne):.0f} max {ne.max()} | time median {np.median(se):.2f}s")
    L.append("")
    for r in rows:
        L.append(f"{r['image']:24s} {r['method']:24s} E_ref={r['E_ref']:.6f} rel={r['rel_err']:+.2e} ang={r['angle_err']:.3f} evals={r['n_eval']} t={r['seconds']:.2f}s")
    open(os.path.join(out, "x3_summary.txt"), "w").write("\n".join(L) + "\n")
    print("\n".join(L[:12]))
