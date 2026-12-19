# r2_x7_timing.py -- X7: computation times, run ALONE on an otherwise idle machine.
# Every step is timed R times (Rosin R_ROSIN times); median and interquartile range are reported,
# with the peak resident memory of the process and the environment.
# Output: out/x7.txt, out/x7.json
import os, sys, json, time, platform
import numpy as np
import cv2, numba, scipy
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from r2_core import *

IMAGES = [("test/exp_ell_bw.png", "Gaussian-ramp ellipse"), ("test/fuzzy_rectangle.png", "fuzzy rectangle"),
          ("test/l14nr001.tif", "leaf photograph"), ("test/mri_scan.png", "MRI slice")]
R = int(os.environ.get("R2_X7_R", "5"))
R_ROSIN = int(os.environ.get("R2_X7_RROSIN", "1"))   # Rosin takes minutes per fit


def peak_rss_mb():
    """Peak resident memory of this process in MB (Linux: ru_maxrss in kB, Windows: PeakWorkingSetSize)."""
    if os.name == "nt":
        import ctypes
        from ctypes import wintypes

        class PMC(ctypes.Structure):
            _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD),
                        ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                        ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t)]
        c = PMC(); c.cb = ctypes.sizeof(PMC)
        k32 = ctypes.WinDLL("kernel32"); psapi = ctypes.WinDLL("psapi")
        k32.GetCurrentProcess.restype = wintypes.HANDLE
        psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(PMC), wintypes.DWORD]
        psapi.GetProcessMemoryInfo(k32.GetCurrentProcess(), ctypes.byref(c), c.cb)
        return c.PeakWorkingSetSize / 2**20
    import resource
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024


def timeit(fn, r):
    ts = []
    for _ in range(r):
        t0 = time.perf_counter(); res = fn(); ts.append(time.perf_counter() - t0)
    q1, q2, q3 = np.percentile(ts, [25, 50, 75])
    return dict(median=q2, iqr=q3 - q1), res


if __name__ == "__main__":
    out = os.path.join(HERE, "out"); os.makedirs(out, exist_ok=True)
    env = dict(python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__, opencv=cv2.__version__,
               numba=numba.__version__, cpu=platform.processor() or platform.machine(), os=platform.platform(),
               threads=1)
    FootprintProjector(np.ones((3, 3))).widths(0.3)              # compile once, not timed
    rows = []
    for path, name in IMAGES:
        mu = load_mu(os.path.join(ROOT, path)); lv = to_levels(mu); m = lv / 255.0
        row = dict(image=name, size=list(mu.shape), support=int((lv > 0).sum()))
        row["setup_footprint"], fp = timeit(lambda: FootprintProjector(m), R)
        row["kept_after_pruning"] = fp.n_kept
        row["one_angle_floor"], _ = timeit(lambda: FloorProjector(m).widths(0.3), R)
        row["one_angle_footprint"], _ = timeit(lambda: FootprintProjector(m).widths(0.3), R)
        row["search_simple36_footprint"], r = timeit(lambda: simple_search(FootprintProjector(m), 36), R)
        row["evals_simple36"] = r["n_eval"]
        row["search_adaptive_footprint"], r = timeit(lambda: adaptive_search(FootprintProjector(m)), R)
        row["evals_adaptive"] = r["n_eval"]
        row["search_hybrid"], r = timeit(lambda: search(m, exact=False), R)
        row["evals_hybrid"] = r["n_eval"]
        row["alpha_cut_rectangles_255"], _ = timeit(lambda: fuzzy_rect(lv), R)
        row["moments"], _ = timeit(lambda: moments(m), R)
        row["rosin"], _ = timeit(lambda: rosin(m), R_ROSIN)
        rows.append(row)
        print(name, {k: (round(v["median"], 3) if isinstance(v, dict) else v) for k, v in row.items()}, flush=True)
    peak = peak_rss_mb()
    json.dump(dict(env=env, rows=rows, peak_rss_mb=peak), open(os.path.join(out, "x7.json"), "w"), indent=1)
    with open(os.path.join(out, "x7.txt"), "w") as f:
        f.write(f"environment: {env}\npeak resident memory: {peak:.0f} MB\nmedian [IQR] in seconds over {R} runs (Rosin {R_ROSIN})\n")
        for row in rows:
            f.write(f"\n{row['image']} {row['size']} support {row['support']} kept {row['kept_after_pruning']}\n")
            for k, v in row.items():
                if isinstance(v, dict):
                    f.write(f"  {k:30s} {v['median']:.4f} [{v['iqr']:.4f}]\n")
                elif k.startswith("evals"):
                    f.write(f"  {k:30s} {v}\n")
    print(open(os.path.join(out, "x7.txt")).read())
