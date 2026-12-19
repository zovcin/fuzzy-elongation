# r2_selftest.py -- checks of r2_core (C1): periodicity, pruning, exact values, R1's two-pixel example.
import sys, time, numpy as np
from r2_core import *

def say(*a): print(*a, flush=True)

# R1's example: pixels (0,0) and (1,0) with membership 1, cos t = 0.6, sin t = 0.8
mu = np.zeros((1, 2)); mu[0, 0] = mu[0, 1] = 1
t = np.arctan2(0.8, 0.6)
fl, fp = FloorProjector(mu), FootprintProjector(mu, prune=False)
say(f"R1 example: floor r(t) = {fl.r(t):.4f}, r(t+pi) = {fl.r(t+np.pi):.4f};  "
    f"footprint r(t) = {fp.r(t):.6f}, r(t+pi) = {fp.r(t+np.pi):.6f}")
assert abs(fp.r(t) - fp.r(t + np.pi)) < 1e-12
for t in np.radians(np.arange(0, 180, 0.7)):
    assert abs(fp.r(t) - fp.r(t + np.pi)) < 1e-9

# pruning is exact
rng = np.random.default_rng(1)
m = np.clip(rng.normal(0.5, 0.3, (60, 70)), 0, 1)
m[m < 0.2] = 0
A, B = FootprintProjector(m, prune=True), FootprintProjector(m, prune=False)
err = max(abs(A.widths(t)[0] - B.widths(t)[0]) for t in np.linspace(0, np.pi, 50))
say(f"pruning: kept {A.n_kept}/{B.n_kept}, max width difference {err:.2e}")

# crisp axis-aligned rectangle of 40 x 10 pixels: exact E = MBR = 4
r = np.zeros((40, 80)); r[15:25, 20:60] = 1
s = search(r); fr = fuzzy_rect(to_levels(r))
say(f"40x10 rectangle: E = {s['E']:.6f} (exact 4), E_MBR = {fr['mbr']['E']:.6f}, [3] = {fr['d3']['E']:.6f}")

# 3-4-5 triangle tie rule on a crisp polygon (continuous check of cut_rectangles without the square)
for path in ["../test/fuzzy_rectangle.png", "../test/exp_ell_bw.png"]:
    mu = load_mu(path)
    t0 = time.time(); d = describe(mu, exact=True, with_rosin=False); t1 = time.time()
    say(f"{path}: E={d['E']:.4f} th={d['theta']:.2f} n_near={d['n_near']} gap={d['gap']:.4f} "
        f"E_MBR={d['E_MBR']:.4f} Et={d['E_MBR_tilde']:.4f} D3={d['E_D3']:.4f} mom={d['E_mom']:.4f} "
        f"evals={d['n_eval']} t_search={d['t_search']:.1f}s t_rect={d['t_rect']:.1f}s total={t1-t0:.1f}s")
    t0 = time.time(); d2 = describe(mu, exact=False, with_rosin=True); t1 = time.time()
    say(f"   hybrid: E={d2['E']:.4f} th={d2['theta']:.2f} evals={d2['n_eval']} t_search={d2['t_search']:.1f}s "
        f"rosin={d2['E_rosin']:.4f} ({d2['t_rosin']:.1f}s)")
