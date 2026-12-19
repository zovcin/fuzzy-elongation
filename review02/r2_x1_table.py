# r2_x1_table.py -- X1: all descriptors on all test images, one membership map mu = g/255,
# pixel-footprint model.  Replaces Tables 1, 3 and 4 of the submitted paper.
# Output: out/x1.json, out/x1.txt
import os, sys, json, time
import numpy as np
import cv2
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from r2_core import *

TEST = [("test/exp_ell_bw.png", "Gaussian-ramp ellipse"), ("test/fuzzy_rectangle.png", "fuzzy rectangle"),
        ("test/l14nr001.tif", "leaf photograph"), ("test/fuzzy_hexagon_bw.png", "fuzzy cut square"),
        ("test/double_fuzzy_hexagon_bw.png", "double fuzzy cut square"), ("test/mri_scan.png", "MRI slice")]
BATCH = [("proba/circle_filled.png", "circle"), ("proba/circle_boundary.png", "circle outline"),
         ("proba/ellipse_filled.png", "ellipse"), ("proba/ellipse_boundary.png", "ellipse outline"),
         ("proba/rectangle_filled.png", "rectangle"), ("proba/rectangle_boundary.png", "rectangle outline"),
         ("proba/triangle_filled.png", "triangle"), ("proba/triangle_boundary.png", "triangle outline"),
         ("proba/hexagon_bw.png", "cut square"), ("proba/turtle-4.gif", "cartoon sprite 1"),
         ("proba/turtle-5.gif", "cartoon sprite 2")]


def one(item):
    path, name = item
    mu = load_mu(os.path.join(ROOT, path))
    t0 = time.time()
    d = describe(mu, exact=True, with_rosin=True)
    lv = to_levels(mu)
    comps = [cv2.connectedComponents((lv >= k).astype(np.uint8), connectivity=8)[0] - 1
             for k in sorted(set(np.linspace(1, int(lv.max()), 16).astype(int)))]
    d.update(file=path, name=name, size=list(mu.shape), max_components=int(max(comps)),
             crisp=bool(len(np.unique(lv)) <= 2), seconds=time.time() - t0)
    return d


if __name__ == "__main__":
    os.makedirs(os.path.join(HERE, "out"), exist_ok=True)
    with Pool(int(os.environ.get("R2_NPROC", "4"))) as p:
        rows = p.map(one, TEST + BATCH, chunksize=1)
    json.dump(rows, open(os.path.join(HERE, "out", "x1.json"), "w"), indent=1)
    with open(os.path.join(HERE, "out", "x1.txt"), "w") as f:
        f.write("name | E th n_near gap | E_MBR E~ axis R | D3 D3~ axis | mom axis | rosin axis | comps\n")
        for d in rows:
            f.write(f"{d['name']:24s} | {d['E']:.4f} {d['theta']:6.1f} {d['n_near']} {d['gap']:.4f} | "
                    f"{d['E_MBR']:.4f} {d['E_MBR_tilde']:.4f} {d['mbr_axis']:6.1f} {d['mbr_R']:.2f} | "
                    f"{d['E_D3']:.4f} {d['E_D3_tilde']:.4f} {d['d3_axis']:6.1f} | {d['E_mom']:.4f} {d['mom_axis']:6.1f} | "
                    f"{d['E_rosin']:.4f} {d['rosin_axis']:6.1f} | {d['max_components']}  ({d['seconds']:.0f}s)\n")
    print(open(os.path.join(HERE, "out", "x1.txt")).read())
