# demo01.py: the elongations of Tables 1 and 2 on the fuzzy cut square

`demo01.py` computes the elongation descriptors of Table 1 for the fuzzy cut square `fuzzy_hexagon_bw.png`. It also computes the directions of their long axes, which are in Table 2. It prints the values from both tables next to its own results, so you can check that the results are reproduced.

The fuzzy cut square has 256 grey levels, so it has 255 different α-cuts. The demo works on any other image as well, crisp or fuzzy.

| Descriptor | What it is |
|---|---|
| **Ê (projection)** | The projection-based elongation of the fuzzy set (Definition 1), with n_near. |
| **Ê_MBR (Def. 3)** | The ratio of sums: the sum of the long sides divided by the sum of the short sides of the minimum-area bounding rectangles of all α-cuts. |
| **Ẽ_MBR (Rem. 2)** | The mean of the aspect ratios of these rectangles. It is shown for comparison. |
| **R** | The agreement of the long-side directions of the cut rectangles, from 0 to 1. R = 1 means all cuts have the same direction, and R = 0 means they have no common direction. |
| **[3]** | The rectangle of Dražić, Ralević and Žunić (2010) on every α-cut, combined as a ratio of sums. |
| **Moments** | The moment-based elongation √(λ₁/λ₂), from the membership-weighted second moments. |
| **Rosin** | The aspect ratio of Rosin's rectangle, fitted to the fuzzy membership by maximising the overlap (Jaccard index). |
| **Comp.** | The largest number of connected components of an α-cut. |

## Requirements

You need Python 3 and the packages in `requirements.txt`: numpy, scipy, opencv-python, numba and pillow. To install them, run

```bash
pip install -r requirements.txt
```

The file is self-contained. It does not import the other scripts of the repository, and it has one numbered section per descriptor, so it can be read from top to bottom. Keep `fuzzy_hexagon_bw.png` in the same folder as `demo01.py`.

## Running it

| Command | What it does |
|---|---|
| `python3 demo01.py` | Computes all descriptors for the fuzzy cut square. It takes about a minute, mostly for Rosin's fit. |
| `python3 demo01.py --no-rosin` | Leaves out Rosin's fit and finishes in a few seconds. |
| `python3 demo01.py image.png` | Computes the same descriptors for another image. |
| `python3 demo01.py image.png --no-rosin` | Does the same without Rosin's fit. |

The first run takes a few seconds longer, because Numba compiles the width computation. The compiled code is cached for later runs.

## Expected output

```
image: .../review02/fuzzy_hexagon_bw.png  (1204 x 1204 pixels, 256 grey levels)

Fitting Rosin's rectangle (a minute or two) ...

Minimum-area bounding rectangles of single alpha-cuts (k = grey level, alpha = k/255):
    k  alpha      long     short   ratio    axis
    1  0.004    824.89    822.48  1.0029  165.0°
   32  0.125    794.86    793.88  1.0012  165.0°
   64  0.251    764.51    763.79  1.0009  165.0°
   96  0.376    734.70    732.99  1.0023  165.0°
  128  0.502    704.65    702.59  1.0029  165.0°
  160  0.627    673.79    672.98  1.0012  165.0°
  192  0.753    643.96    642.30  1.0026  165.0°
  224  0.878    613.76    611.97  1.0029  165.0°
  255  1.000    583.84    583.37  1.0008  165.0°
E_MBR = sum(long) / sum(short) over all 255 cuts

descriptor       elongation  Table 1   long axis  Table 2  note
E (projection)       1.3180   1.3180       30.2°    30.2°  n_near = 1
E_MBR (Def. 3)       1.0022   1.0022         ---      ---  R = 1.00
E~_MBR (Rem. 2)      1.0022   1.0022
[3]                  1.3180   1.3180       30.2°    30.2°  R = 1.00
Moments              1.1525   1.1525       29.6°    29.6°
Rosin                1.0071   1.0071         ---      ---  IoU = 0.8198, 61 s

Largest number of components of an alpha-cut: 1  (Table 1: 1)
Times: projection 3.09 s, rectangles of all cuts 0.30 s.
Long axes are in degrees mod 180, in image coordinates (row index grows downwards).
The projection axis is theta + 90°, the direction of the larger width w_b.
```

The times depend on the computer. The elongations should agree with Table 1 to all four decimals, and the axes should agree with Table 2 to one decimal.

## Reading the output

**The α-cut table.** The first table lists the minimum-area bounding rectangles of nine α-cuts, from the lowest cut (k = 1) to the core (k = 255). The α-cuts of the fuzzy cut square are nested cut squares, and each of their rectangles is almost a square, with ratios from 1.0008 to 1.0029. Ê_MBR adds up the long and short sides of all 255 rectangles, so it also comes out close to 1.

**Why Ê and Ê_MBR differ.** The projections of the shape are longest at 30.2°, which gives Ê = 1.3180. The minimum-area rectangles do not follow that direction, so they see an almost square shape. This is the difference between the two descriptors that the paper studies. Theorem 2, Corollary 1 and Theorem 3 of the paper give conditions under which Ê ≥ Ê_MBR.

**The long axes.** A direction is shown only when it is meaningful, by the same rule as Table 2. Otherwise the output shows "---". The rule is:
- the elongation is at least 1.01, and
- for the α-cut aggregates (Ê_MBR and [3]), also R ≥ 0.5.

This is why Ê_MBR and Rosin show "---". Their elongations are below 1.01, so the rectangles are nearly squares and have no clear long side.

**n_near.** This is the number of distinct local maxima of w_b/w_a within 1% of the largest one. n_near = 1 means that the long axis of Ê is well defined.

**The projection axis.** The long axis of Ê is θ + 90°, the direction of the larger width w_b, where θ is the maximising angle.

## Other images

Any grey-level image can be used. For example, `python3 demo01.py hexagon_bw.png` gives the crisp cut square of Table 5 (Ê = 1.3182, MBR = 1.0000, [3] = 1.3182, moments 1.1521, Rosin 1.0018). For a crisp image all α-cuts are the same set, so Ê_MBR = Ẽ_MBR is the aspect ratio of the classical MBR, and the α-cut table shows the same rectangle on every line. To reproduce another row of Table 1, give the path of its image, for example `python3 demo01.py ../test/exp_ell_bw.png` for the Gaussian-ramp ellipse. The image is read as a fuzzy set with membership g/255, where g is the grey level from 0 to 255. If the border of the image is bright, the image is inverted first. The Table 1 and Table 2 columns stay empty for any image other than `fuzzy_hexagon_bw.png`.

## Digital model

Each pixel is a closed unit square with membership g/255. The α-cut k is the set of pixels with grey level at least k, for k = 1, …, 255. The widths and the rectangles are computed exactly for the union of these squares. This is the model of Section 5.1 of the paper.
