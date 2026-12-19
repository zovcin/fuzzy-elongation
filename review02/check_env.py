#!/usr/bin/env python3
# -----------------------------------------------------------------------------
# check_env.py -- collect the Python and package versions that the scripts of
# this folder need, and test that the key packages work.
#
# It uses only the standard library, so it runs before anything is installed.
#
# Usage (Windows):   py -3.14 check_env.py          or   python check_env.py
# Usage (Linux):     python3 check_env.py
#
# The report is printed and also written to check_env_report.txt next to this
# script. Send that file back.
# -----------------------------------------------------------------------------
import importlib
import importlib.metadata as md
import io
import locale
import os
import platform
import struct
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPORT = os.path.join(HERE, "check_env_report.txt")

# Distribution name on PyPI -> module name to import.
PACKAGES = [("numpy", "numpy"), ("scipy", "scipy"), ("opencv-python", "cv2"), ("numba", "numba"),
            ("llvmlite", "llvmlite"), ("pillow", "PIL"), ("matplotlib", "matplotlib")]

buf = io.StringIO()


def out(line=""):
    print(line)
    buf.write(line + "\n")


def section(title):
    out()
    out("=" * 72)
    out(title)
    out("=" * 72)


# ----------------------------------------------------------------- system
section("System")
out(f"date              : {time.strftime('%Y-%m-%d %H:%M:%S')}")
out(f"platform          : {platform.platform()}")
out(f"machine           : {platform.machine()}  ({struct.calcsize('P') * 8}-bit Python)")
out(f"processor         : {platform.processor() or '?'}")
out(f"CPU cores         : {os.cpu_count()}")
out(f"python            : {sys.version.split()[0]}  ({platform.python_implementation()})")
out(f"python executable : {sys.executable}")
out(f"in a venv         : {sys.prefix != sys.base_prefix}  (prefix {sys.prefix})")
out(f"GIL enabled       : {getattr(sys, '_is_gil_enabled', lambda: True)()}")
out(f"stdout encoding   : {sys.stdout.encoding}")
out(f"locale encoding   : {locale.getpreferredencoding(False)}")
out(f"UTF-8 mode        : {sys.flags.utf8_mode}  (PYTHONUTF8={os.environ.get('PYTHONUTF8', '')})")
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS", "NUMBA_CACHE_DIR"):
    out(f"{v:18s}: {os.environ.get(v, '')}")

# ----------------------------------------------------------------- requirements
section("requirements.txt of this folder")
req = os.path.join(HERE, "requirements.txt")
if os.path.exists(req):
    for line in open(req, encoding="utf-8"):
        if line.strip():
            out("  " + line.rstrip())
else:
    out("  (not found)")

# ----------------------------------------------------------------- installed versions
section("Installed packages needed by the scripts")
installed = {}
for dist, mod in PACKAGES:
    ver = None
    names = [dist] + (["opencv-python-headless", "opencv-contrib-python", "opencv-contrib-python-headless"]
                      if dist == "opencv-python" else [])
    for name in names:
        try:
            ver = md.version(name) + ("" if name == dist else f"  (as {name})")
            break
        except md.PackageNotFoundError:
            pass
    if ver is None:
        ver = "NOT INSTALLED by pip (see the import test below)"
    installed[dist] = ver
    out(f"  {dist:16s} {ver or 'NOT INSTALLED'}")

section("Import test")
for dist, mod in PACKAGES:
    t = time.perf_counter()
    try:
        m = importlib.import_module(mod)
        out(f"  import {mod:12s} OK    {getattr(m, '__version__', '?'):12s} {time.perf_counter() - t:.2f} s")
    except Exception as e:  # noqa: BLE001
        out(f"  import {mod:12s} FAILED  {type(e).__name__}: {e}")

# ----------------------------------------------------------------- functional tests
section("Functional tests")


def test(name, fn):
    t = time.perf_counter()
    try:
        res = fn()
        out(f"  {name:34s} OK      {res}  ({time.perf_counter() - t:.2f} s)")
    except Exception as e:  # noqa: BLE001
        out(f"  {name:34s} FAILED  {type(e).__name__}: {e}")


def t_numpy():
    import numpy as np
    a = np.linalg.eigvalsh(np.array([[2.0, 1.0], [1.0, 2.0]]))
    return f"eigenvalues {a.round(6).tolist()}"


def t_scipy():
    from scipy.optimize import minimize_scalar
    from scipy.ndimage import minimum_filter  # noqa: F401
    r = minimize_scalar(lambda x: (x - 1.234) ** 2, bounds=(0, 3), method="bounded")
    return f"minimum at {r.x:.4f}"


def t_numba():
    import numpy as np
    from numba import njit

    @njit(cache=False)
    def s(x):
        t = 0.0
        for v in x:
            t += v
        return t
    return f"njit sum {s(np.arange(10.0))}"


def t_cv2():
    import numpy as np
    import cv2
    pts = np.array([[0, 0], [10, 0], [10, 5], [0, 5]], np.float32)
    (cx, cy), (w, h), ang = cv2.minAreaRect(pts)
    hull = cv2.convexHull(pts.astype(np.int32))
    return f"minAreaRect {w:.0f} x {h:.0f}, hull {len(hull)} points"


def t_pil():
    from PIL import Image
    p = os.path.join(HERE, "fuzzy_hexagon_bw.png")
    if not os.path.exists(p):
        return "fuzzy_hexagon_bw.png not here, skipped"
    im = Image.open(p)
    return f"read fuzzy_hexagon_bw.png {im.size} mode {im.mode}"


def t_mpl():
    import matplotlib
    return f"default backend {matplotlib.get_backend()}"


def t_pool():
    # Windows starts worker processes with "spawn". This checks that it works.
    import multiprocessing as mp
    with mp.get_context().Pool(2) as p:
        r = p.map(abs, [-1, -2, -3])
    return f"start method {mp.get_start_method()}, result {r}"


def t_unicode():
    s = "°  θ  μ  α  ≥  Ê"
    s.encode(sys.stdout.encoding or "ascii")
    return "degree sign and Greek letters print"


test("numpy linear algebra", t_numpy)
test("scipy optimize + ndimage", t_scipy)
test("numba njit compile", t_numba)
test("opencv minAreaRect + convexHull", t_cv2)
test("pillow read PNG", t_pil)
test("matplotlib backend", t_mpl)
if __name__ == "__main__":
    test("multiprocessing Pool", t_pool)
test("console prints ° and Greek", t_unicode)

# ----------------------------------------------------------------- input files
# Every file and folder that the scripts of run_all read, relative to the
# folder above review02 (ROOT in the scripts).
section("Input files of the scripts (relative to the folder above review02)")
ROOT = os.path.dirname(HERE)
NEEDED = [
    "review01/r1_core.py", "review/rosin_rectangularity.py",
    "test/exp_ell_bw.png", "test/fuzzy_rectangle.png", "test/l14nr001.tif", "test/fuzzy_hexagon_bw.png",
    "test/double_fuzzy_hexagon_bw.png", "test/mri_scan.png",
    "proba/circle_filled.png", "proba/circle_boundary.png", "proba/ellipse_filled.png", "proba/ellipse_boundary.png",
    "proba/rectangle_filled.png", "proba/rectangle_boundary.png", "proba/triangle_filled.png",
    "proba/triangle_boundary.png", "proba/hexagon_bw.png", "proba/turtle-4.gif", "proba/turtle-5.gif",
    "review02/hexagon_bw.png", "review02/fuzzy_hexagon_bw.png",
]
missing = [p for p in NEEDED if not os.path.isfile(os.path.join(ROOT, p))]
out(f"  {len(NEEDED) - len(missing)} of {len(NEEDED)} files found")
for p in missing:
    out(f"  MISSING: {p}")
for folder, ext, expected, used_by in (("MPEG-7", ".gif", 1402, "r2_x6_datasets.py mpeg7"),
                                       ("leaves", ".tif", 75, "r2_x6_datasets.py leaves")):
    d = os.path.join(ROOT, folder)
    n = len([f for f in os.listdir(d) if f.lower().endswith(ext)]) if os.path.isdir(d) else 0
    flag = "OK" if n == expected else "MISSING" if n == 0 else "CHECK"
    out(f"  {flag:8s}{folder}/*{ext}: {n} files (expected {expected}, used by {used_by})")

# ----------------------------------------------------------------- pip
section("pip")
for args in (["--version"], ["list", "--format=freeze"]):
    try:
        r = subprocess.run([sys.executable, "-m", "pip", *args], capture_output=True, text=True, timeout=120)
        txt = (r.stdout or r.stderr).strip()
        out(f"  pip {' '.join(args)}:")
        for line in txt.splitlines():
            out("    " + line)
    except Exception as e:  # noqa: BLE001
        out(f"  pip {' '.join(args)} FAILED: {e}")

# ----------------------------------------------------------------- other Pythons (Windows launcher)
if os.name == "nt":
    section("Python versions known to the py launcher")
    try:
        r = subprocess.run(["py", "--list-paths"], capture_output=True, text=True, timeout=30)
        out((r.stdout or r.stderr).rstrip())
    except Exception as e:  # noqa: BLE001
        out(f"  py launcher not available: {e}")

# ----------------------------------------------------------------- write report
if __name__ == "__main__":
    with open(REPORT, "w", encoding="utf-8") as f:
        f.write(buf.getvalue())
    print(f"\nReport written to {REPORT}")
