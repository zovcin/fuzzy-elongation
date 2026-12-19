# r2_make_ellipse.py -- C3: the Gaussian-ramp ellipse of Table 1 without frame clipping.
# Same shape as exp_ellipsis.py (a = 3, b = 2, rotation pi/3, mu = exp(-x^2/a^2 - y^2/b^2)),
# but 68 px per unit instead of 100, so the whole support {mu >= 1/255} lies inside the
# 1024 x 1024 frame, and rounding instead of truncation, so the height is 255.
# All alpha-cuts are homothetic ellipses with a/b = 1.5.
import os, math, shutil, numpy as np
from PIL import Image
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
a, b, theta, size, scale = 3.0, 2.0, math.pi / 3, 1024, 68.0
coords = np.linspace(-size // 2, size // 2, size)
y, x = np.meshgrid(coords, coords)
x, y = x / scale, y / scale
xr = math.cos(theta) * x + math.sin(theta) * y
yr = -math.sin(theta) * x + math.cos(theta) * y
g = np.round(255 * np.exp(-xr ** 2 / a ** 2 - yr ** 2 / b ** 2)).astype(np.uint8)
assert g[0].max() == g[-1].max() == g[:, 0].max() == g[:, -1].max() == 0, "support touches the frame"
out = os.path.join(ROOT, "test", "exp_ell_bw.png")
old = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "exp_ell_bw_clipped_submitted.png")
os.makedirs(os.path.dirname(old), exist_ok=True)
if not os.path.exists(old):
    shutil.copy(out, old)
Image.fromarray(g).save(out)
print("written", out, "height", g.max(), "support pixels", int((g > 0).sum()))
