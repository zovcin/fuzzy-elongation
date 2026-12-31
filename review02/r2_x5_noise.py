# r2_x5_noise.py -- X5 (and the noise part of X4): robustness of all descriptors to
# outlier pixels and grey-level noise.  Seeded, so every run gives the same numbers.
#   stray pixels: 1, 5, 20 pixels with membership 1, 0.5 or U(0,1), placed uniformly in the
#                 background (mu = 0) of the image
#   density:      0.01 %, 0.1 %, 1 % of all pixels, membership 1
#   grey noise:   g + N(0, sigma^2), sigma = 2, 5, 10 grey levels, rounded and clipped
# Placements: P per configuration (Rosin's fit, which is slow, on the first P_ROSIN only).
# Run: "python r2_x5_noise.py" (first run, 4 images), "... extend" (2 more images, then placements P..P_EXT-1
# of the first 4 images, appended to out/x5_ext.jsonl), "... rosin" (round 2: Rosin's fit on placements
# 1..P_ROSIN2-1 of the configurations of the paper's table, same seeds, appended to out/x5_rosin.jsonl),
# "... summary" (merge all saved rows).
# Output: out/x5.csv, out/x5_clean.json, out/x5_summary.txt
import os, sys, csv, json, time
import numpy as np
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from r2_core import *

IMAGES = [("test/exp_ell_bw.png", "Gaussian-ramp ellipse"), ("test/fuzzy_rectangle.png", "fuzzy rectangle"),
          ("test/fuzzy_hexagon_bw.png", "fuzzy cut square"), ("test/l14nr001.tif", "leaf photograph"),
          # added in the extension run; appending keeps the seeds of the first four images unchanged
          ("test/double_fuzzy_hexagon_bw.png", "double fuzzy cut square"), ("test/mri_scan.png", "MRI slice")]
N_FIRST = 4                                            # images of the first run
P_EXT = int(os.environ.get("R2_X5_PEXT", "50"))        # placements of the first-run images after the extension
CONFIGS = ([("pixels", n, m) for n in (1, 5, 20) for m in ("1", "0.5", "U")] +
           [("density", d, "1") for d in (1e-4, 1e-3, 1e-2)] +
           [("gauss", s, "-") for s in (2, 5, 10)])
P = int(os.environ.get("R2_X5_P", "20"))
P_ROSIN = int(os.environ.get("R2_X5_PROSIN", "1"))   # Rosin takes minutes per fit
P_ROSIN2 = int(os.environ.get("R2_X5_PROSIN2", "20"))  # round 2: Rosin placements for the table configurations
TABLE_CONFIGS = [("pixels", 1, "1"), ("pixels", 20, "1"), ("pixels", 20, "U"), ("density", 1e-3, "1"),
                 ("density", 1e-2, "1"), ("gauss", 2, "-"), ("gauss", 10, "-")]
KEYS = [("E", "proj_axis"), ("E_MBR", "mbr_axis"), ("E_MBR_open", "mbr_open_axis"), ("E_D3", "d3_axis"),
        ("E_mom", "mom_axis"), ("E_rosin", "rosin_axis")]


def perturb(levels, cfg, seed):
    rng = np.random.default_rng(seed)
    g = levels.astype(np.int32).copy()
    kind, amount, memb = cfg
    if kind == "gauss":
        g = np.clip(np.round(g + rng.normal(0, amount, g.shape)), 0, 255)
        return g.astype(np.uint8)
    bg = np.flatnonzero(g.ravel() <= 5)          # background: mu < 0.02, as in the submitted paper
    n = int(amount) if kind == "pixels" else max(1, int(round(amount * g.size)))
    idx = rng.choice(bg, size=n, replace=False)
    if memb == "1":
        v = np.full(n, 255)
    elif memb == "0.5":
        v = np.full(n, 128)
    else:
        v = rng.integers(1, 256, n)
    g.ravel()[idx] = v
    return g.astype(np.uint8)


def task(args):
    path, cfg, k = args
    lv = to_levels(load_mu(os.path.join(ROOT, path)))
    seed = k + 1000 * CONFIGS.index(cfg) + 100000 * [p_ for p_, _ in IMAGES].index(path)
    noisy = perturb(lv, cfg, seed)
    t0 = time.time()
    d = describe(noisy / 255.0, exact=False, with_rosin=(k < P_ROSIN), mbr_open=True)
    row = dict(image=path, kind=cfg[0], amount=cfg[1], memb=cfg[2], k=k, seed=seed, seconds=time.time() - t0)
    for e, a in KEYS:
        row[e] = d.get(e, float("nan")); row[a] = d.get(a, float("nan"))
    row["n_near"], row["gap"], row["mbr_R"] = d["n_near"], d["gap"], d["mbr_R"]
    return row


def task_rosin(args):
    """Rosin's fit only, on exactly the noisy image of task(args)."""
    path, cfg, k = args
    lv = to_levels(load_mu(os.path.join(ROOT, path)))
    seed = k + 1000 * CONFIGS.index(cfg) + 100000 * [p_ for p_, _ in IMAGES].index(path)
    noisy = perturb(lv, cfg, seed)
    t0 = time.time()
    ro = rosin(to_levels(noisy / 255.0).astype(np.float64) / 255.0)     # the same m as in describe()
    return dict(image=path, kind=cfg[0], amount=cfg[1], memb=cfg[2], k=k, seed=seed, seconds=time.time() - t0,
                E_rosin=ro["E"], rosin_axis=ro["angle"])


def merge_rosin(rows, extra):
    """Put the round-2 Rosin fits into the rows of the same image, configuration and placement."""
    idx = {(r["image"], r["kind"], r["amount"], r["memb"], r["k"]): r for r in rows}
    for e in extra:
        r = idx.get((e["image"], e["kind"], e["amount"], e["memb"], e["k"]))
        if r is not None:
            r["E_rosin"], r["rosin_axis"] = e["E_rosin"], e["rosin_axis"]
    return rows


def clean(path):
    d = describe(load_mu(os.path.join(ROOT, path)), exact=False, with_rosin=True, mbr_open=True)
    return path, {k: d[k] for e, a in KEYS for k in (e, a) if k in d} | dict(n_near=d["n_near"], gap=d["gap"], mbr_R=d["mbr_R"])


def summarise(rows, ref):
    for r in rows:
        c = ref[r["image"]]
        for e, a in KEYS:
            r["d_" + e] = 100 * (r[e] / c[e] - 1) if e in c else float("nan")
            r["d_" + a] = ang_diff(r[a], c[a]) if a in c else float("nan")
    L = ["relative change of the elongation in %: median [IQR] max|.| ; axis change in degrees: median (max)"]
    for path, name in IMAGES:
        R0 = [r for r in rows if r["image"] == path]
        if not R0:
            continue
        L.append(f"== {name}  ({len({r['k'] for r in R0})} placements)")
        for cfg in CONFIGS:
            R = [r for r in R0 if (r["kind"], r["amount"], r["memb"]) == cfg]
            s = f"{cfg[0]:7s} {str(cfg[1]):6s} {cfg[2]:3s}| n={len(R):3d} |"
            for e, a in KEYS:
                v = np.array([r["d_" + e] for r in R]); v = v[~np.isnan(v)]
                ax = np.array([r["d_" + a] for r in R]); ax = ax[~np.isnan(ax)]
                if v.size == 0:
                    s += f" {e}: -  |"; continue
                q1, q2, q3 = np.percentile(v, [25, 50, 75])
                s += f" {e}: {q2:+.2f} [{q1:+.2f},{q3:+.2f}] {np.abs(v).max():.2f} ax {np.median(ax):.1f}({ax.max():.1f}) |"
            L.append(s)
    return L


def read_jsonl(*names):
    rows = []
    for n in names:
        if os.path.exists(n):
            rows += [json.loads(l) for l in open(n) if l.strip()]
    return rows


if __name__ == "__main__":
    out = os.path.join(HERE, "out"); os.makedirs(out, exist_ok=True)
    nproc = int(os.environ.get("R2_NPROC", "4"))
    mode = sys.argv[1] if len(sys.argv) > 1 else "first"
    part1, part2 = os.path.join(out, "x5_partial.jsonl"), os.path.join(out, "x5_ext.jsonl")
    part3 = os.path.join(out, "x5_rosin.jsonl")
    if mode == "rosin":
        order = ["test/l14nr001.tif", "test/fuzzy_hexagon_bw.png", "test/double_fuzzy_hexagon_bw.png",
                 "test/exp_ell_bw.png", "test/mri_scan.png", "test/fuzzy_rectangle.png"]   # slowest first
        jobs = [(path, cfg, k) for path in order for cfg in TABLE_CONFIGS for k in range(P_ROSIN, P_ROSIN2)]
        done = {(r["image"], r["kind"], r["amount"], r["memb"], r["k"]) for r in read_jsonl(part3)}
        jobs = [j for j in jobs if (j[0], j[1][0], j[1][1], j[1][2], j[2]) not in done]
        print(f"rosin: {len(jobs)} jobs", flush=True)
        with Pool(nproc) as p, open(part3, "a") as fp:
            for i, r in enumerate(p.imap_unordered(task_rosin, jobs, chunksize=1)):
                fp.write(json.dumps(r) + "\n"); fp.flush()
                print(f"{i + 1}/{len(jobs)} {r['image']} {r['kind']} {r['amount']} {r['memb']} k={r['k']} "
                      f"{r['seconds']:.0f}s", flush=True)
    if mode in ("first", "extend"):
        with Pool(nproc) as p:
            if mode == "first":
                todo = IMAGES[:N_FIRST]
                jobs = [(path, cfg, k) for path, _ in todo for cfg in CONFIGS for k in range(P)]
                part = part1
            else:
                todo = IMAGES[N_FIRST:]
                jobs = [(path, cfg, k) for path, _ in todo for cfg in CONFIGS for k in range(P)]   # new images first
                jobs += [(path, cfg, k) for k in range(P, P_EXT) for path, _ in IMAGES[:N_FIRST] for cfg in CONFIGS]
                part = part2
            cj = os.path.join(out, "x5_clean.json")
            ref = json.load(open(cj)) if os.path.exists(cj) else {}
            ref.update(dict(p.map(clean, [p_ for p_, _ in todo if p_ not in ref], chunksize=1)))
            json.dump(ref, open(cj, "w"), indent=1)
            print(f"{mode}: {len(jobs)} jobs", flush=True)
            with open(part, "a" if mode == "extend" else "w") as fp:   # every row is saved as soon as it is computed
                done = {(r["image"], r["kind"], r["amount"], r["memb"], r["k"]) for r in read_jsonl(part)} if mode == "extend" else set()
                jobs = [j for j in jobs if (j[0], j[1][0], j[1][1], j[1][2], j[2]) not in done]
                for r in p.imap_unordered(task, jobs, chunksize=1):
                    fp.write(json.dumps(r) + "\n"); fp.flush()
    # "summary" (or the end of a run): merge all saved rows
    ref = json.load(open(os.path.join(out, "x5_clean.json")))
    rows = merge_rosin(read_jsonl(part1, part2), read_jsonl(part3))
    L = summarise(rows, ref)
    with open(os.path.join(out, "x5.csv"), "w", newline="") as f:
        keys = list(dict.fromkeys(k for r in rows for k in r))
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows)
    open(os.path.join(out, "x5_summary.txt"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))
