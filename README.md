# fuzzy-elongation

Code, test images and results for the paper

> N. Ralević, A. Stamenković, Z. Ovcin. *Projection-based and bounding-rectangle elongation of two-dimensional fuzzy sets: comparison and application.* Submitted to *Mathematics* (MDPI), 2026.

A grey-level image is treated as a fuzzy set: a pixel with grey level g has membership μ = g/255 on its whole unit square. The code computes the elongation and the orientation of such a fuzzy set with these descriptors:

| Descriptor | What it is |
|---|---|
| **Ê** (projection) | The largest ratio of the fuzzy projection widths w_b/w_a over all angles. It comes with n_near, the number of maxima within 1% of the best one. |
| **Ê_MBR** | Sum of the long sides divided by the sum of the short sides of the minimum-area bounding rectangles (MBRs) of all α-cuts. |
| **Ẽ_MBR** | The mean aspect ratio of these rectangles. |
| **R** | Agreement of the long-side directions of the α-cut rectangles (0 to 1). |
| **[3]** | The rectangle of Dražić, Ralević and Žunić (2010) on every α-cut, as a ratio of sums. |
| **Moments** | √(λ₁/λ₂) of the membership-weighted second moments. |
| **Rosin** | Aspect ratio of Rosin's rectangle, fitted to μ by maximising the overlap (IoU). |

All widths and rectangles are exact for the pixel-square model. They are not approximated by sampling.

## Contents

```
review02/            scripts that produce all tables and figures of the paper
  r2_core.py         the descriptors (projection widths, search, α-cut rectangles, moments, Rosin)
  r2_selftest.py     checks against exact values
  r2_x1_table.py     Tables 1, 2 and 5
  r2_x3_search.py    Table 4 (accuracy of the angular search)
  r2_x2_digitisation.py  Table 6 (digitisation error on shapes with known values)
  r2_x5_noise.py     Table 7 (noise)
  r2_x6_datasets.py  Table 8 (MPEG-7) and the Swedish-leaf results
  r2_x7_timing.py    Table 9 (computation times)
  r2_figures.py      Figures 1 and 2 (written to test/*_MBRs.png)
  r2_make_ellipse.py the Gaussian-ramp ellipse test/exp_ell_bw.png
  demo01.py, .md     all descriptors on one image, with the paper's values next to them
  demo02.py, .md     step-by-step construction of a figure, for debugging in VSCode
  check_env.py       checks Python, the packages and the input files
  run_all.sh/.bat    runs every experiment in order
  run_demos.bat      runs the demos (Windows)
  out/               the results reported in the paper (logs, CSV, JSON, summaries)
review01/r1_core.py  image loading and helper functions
review/rosin_rectangularity.py   Rosin's robust rectangle
test/                the six test images of Table 1, and the figures
proba/               the crisp shapes of Table 5
```

The folder names are kept as they are because the scripts find their inputs relative to them.

## Installation

Python 3.13 with the versions used for the paper:

```
python -m pip install -r review02/requirements.txt matplotlib
```

Python 3.14 (newer numpy, scipy and numba; see *Reproducibility* below):

```
python -m pip install -r review02/requirements-py314.txt
```

Then check the environment:

```
cd review02
python check_env.py
```

It lists the installed versions, runs a few functional tests and reports which input files are missing. On Windows, set `PYTHONUTF8=1` first if the console uses a code page such as cp1252.

## Quick start

```
cd review02
python demo01.py                       # the fuzzy cut square, compared with Tables 1 and 2
python demo01.py hexagon_bw.png --no-rosin
python demo02.py ../test/mri_scan.png  # step by step; figures in out/demo02/
```

See `review02/demo01.md` and `review02/demo02.md` for details.

## Reproducing the paper

```
cd review02
./run_all.sh          # Linux / macOS
run_all.bat           # Windows
```

Each script writes its log to `out/log_<script>.txt` and its results to `out/`. The whole run takes about 20 hours on a 4-core machine, most of it in `r2_x5_noise.py`. Its step `r2_x5_noise.py rosin` alone takes about 12 hours: it fits Rosin's rectangle to the first 20 noise realisations of the seven configurations in Table 7, with the same seeds as the other descriptors (added in v1.1, for the second review round). Each script can also be run on its own, for example `python r2_x1_table.py`. Before rerunning the noise experiment from scratch, delete `out/x5_clean.json`, `out/x5_partial.jsonl`, `out/x5_ext.jsonl` and `out/x5_rosin.jsonl`. Otherwise the saved rows are reused. `r2_x7_timing.py` runs last and should run on an idle machine.

### Third-party data, not included

These files are not ours to redistribute. Download them from the original sources and put them in the repository root as shown:

| Path | Used by | Source |
|---|---|---|
| `MPEG-7/*.gif` (1402 files) | `r2_x6_datasets.py mpeg7` | MPEG-7 CE-Shape-1 (Latecki, Lakämper, Eckhardt, CVPR 2000) |
| `leaves/*.tif` (75 files) | `r2_x6_datasets.py leaves` | Swedish leaf data set, one species (Söderkvist 2001), https://cvl.isy.liu.se/research/datasets/swedish-leaf |
| `test/l14nr001.tif` | X1, X5, X7, the leaf rows | the same Swedish leaf data set |
| `proba/turtle-4.gif`, `proba/turtle-5.gif` | X1, the cartoon-sprite rows of Table 5 | MPEG-7 CE-Shape-1 |

Without them, the scripts stop at the first missing file. `check_env.py` lists what is missing.

## Reproducibility

- Every random choice is seeded, so a rerun gives the same numbers.
- With the versions in `review02/requirements.txt` (Python 3.13, numpy 2.2.4, scipy 1.15.3, numba 0.61.2, opencv-python 4.10.0.84), all values in `out/` are reproduced exactly.
- With numpy ≥ 2.5, all values are still identical except Rosin's fit. Rosin's fit is a local optimisation of a non-smooth objective, and with numpy 2.5 it can stop at a slightly different optimum. This was checked on Linux and on Windows 11.

## Image sources and licences

- `test/mri_scan.png` is the image `Tr-pi_998.jpg` of the *Brain Tumor MRI Dataset* by M. Nickparvar, version 2, Kaggle, https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset, licensed under CC BY 4.0. It is stored as PNG.
- All other images in this repository were made by the authors and are covered by the MIT licence, like the code.

## Licence

MIT, see `LICENSE`.

## Citation

Please cite the paper and this software. The metadata are in `CITATION.cff`. The archived version is on Zenodo, https://doi.org/10.5281/zenodo.25417345.
