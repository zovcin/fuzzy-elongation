# demo02.py: how the rectangle figures are made, step by step

The paper draws figures such as `test/mri_scan_MBRs.png`, which show three rectangles on a test image. `r2_figures.py` makes these figures in one function. `demo02.py` does the same computation in seven steps, and shows every intermediate image and number on the way, so that it can be followed and debugged. It works on any grey-level image. For the six test images of Table 1, it also prints the paper's values next to its own results.

The figure draws three kinds of rectangles on the image.

| Colour | Rectangle | Aspect ratio |
|---|---|---|
| **red, solid** | **The mean MBR.** Its sides are the mean long side l̄ and the mean short side s̄ of the minimum-area bounding rectangles (MBRs) of all α-cuts. Its centre is the mean centre of these rectangles, and its direction is the circular mean of their long sides. | Ê_MBR = l̄ / s̄ (Definition 3) |
| **green, dashed** | **The projection rectangle.** Its sides are w_a and w_b at the maximising angle θ̂, and it is drawn at the centre of the red rectangle. | Ê (Definition 1) |
| **orange, dotted** | **Two rectangles with the mean of the ratios of the cut MBRs as their aspect ratio.** They have the same centre and direction as the red rectangle. One has sides Ẽ_MBR·s̄ and s̄, the other l̄ and l̄/Ẽ_MBR. | Ẽ_MBR (Remark 2) |

## Requirements

You need Python 3 with numpy, scipy, opencv-python, numba, pillow and matplotlib. Install them with

```bash
python -m pip install -r requirements.txt matplotlib        # Python 3.13, the versions used for the paper
python -m pip install -r requirements-py314.txt             # Python 3.14
```

`demo02.py` imports the functions for the widths and the convex hulls from `demo01.py`, so keep the two files in the same folder. The test images are in the folder `test` next to `review02`.

## Choosing the image

| How | Example |
|---|---|
| Default | the MRI slice, `test/mri_scan.png` |
| Command line | `python demo02.py ../test/l14nr001.tif` |
| VSCode cells or debugger | change `IMAGE` in Step 0 |

The paper's values are printed for these six images of Table 1:

- `exp_ell_bw.png`, the Gaussian-ramp ellipse
- `fuzzy_rectangle.png`, the fuzzy rectangle
- `l14nr001.tif`, the leaf photograph
- `fuzzy_hexagon_bw.png`, the fuzzy cut square
- `double_fuzzy_hexagon_bw.png`, the double fuzzy cut square
- `mri_scan.png`, the MRI slice

For any other image the script prints only its own values.

## Running it

| How | What happens |
|---|---|
| **VSCode, cell by cell** | Open `demo02.py`. Each step is a cell that starts with `# %%`. Click *Run Cell* above a cell, or press Shift+Enter inside it, and run the cells in order. The plots appear in the Interactive Window, and all variables stay there for inspection. |
| **VSCode debugger** | Set breakpoints and press F5 (*Python Debugger: Current File*). Each step opens its figure in a window, and closing the window continues the run. Press F11 on `cut_mbr(...)` or `proj.widths(...)` to step into the computations. To debug another image, change `IMAGE` in Step 0 or add the path to `args` in `launch.json`. |
| **Terminal, with windows** | `python demo02.py` or `python demo02.py <image>` |
| **Terminal, no windows** | Set `DEMO_SHOW=0`, and the figures are only saved. On Linux, run `DEMO_SHOW=0 python3 demo02.py`. In Windows cmd, run `set DEMO_SHOW=0` and then `python demo02.py`. |

Every figure is saved to `review02/out/demo02/<image name>/`. The figures of the paper in `test/` are never overwritten.

Run times on a laptop, without windows:
- most images: about 10 seconds;
- the leaf photograph, with 2.4 million pixels: about 80 seconds.

## The seven steps

| Step | What it does | Figure |
|---|---|---|
| 0 | Settings and imports. Chooses the image and the output folder, and loads the paper's values if the image is in Table 1. | none |
| 1 | Reads the image and scales the grey values to [0, 1]. | `step1_raw.png` |
| 2 | Builds the membership μ = g/255. The image is inverted if the mean of a 10-pixel border is above 0.5, as for the leaf on white paper. Also shows the histogram of the grey levels. | `step2_levels.png` |
| 3 | Computes the largest number of connected components over 16 evenly spaced α-cuts, which is the Comp. column of Table 1. Shows eight α-cuts {g ≥ k} from the lowest to the core, with their convex hulls. | `step3_cuts.png` |
| 4 | Computes the MBR of every α-cut. Prints every 25th cut, the five cuts with the largest aspect ratio (marked \*) and the core. Plots the long side, short side, aspect ratio and direction against k. | `step4_cut_mbrs.png` |
| 5 | Combines the cut MBRs into the mean MBR: Ê_MBR as the ratio of the sums, Ẽ_MBR as the mean of the ratios, and R. The direction is reported only if Ê_MBR ≥ 1.01 and R ≥ 0.5, as in Table 2. Also finds the thin cuts, those with an aspect ratio more than 10 times the median, and gives Ẽ_MBR without them. Step 5b zooms in on the cut with the largest aspect ratio. | `step5b_largest_ratio_cut.png` |
| 6 | Runs the projection search for Ê. Reports the number of pixels left after the exact pruning, the local maxima, n_near, w_a, w_b and the long axis θ̂ + 90°. Plots r(θ) on a 1° grid. | `step6_r_theta.png` |
| 7 | Draws the final figure exactly as `r2_figures.py` does. | `<image name>_MBRs.png` |

## Expected results

All values agree with Tables 1 and 2 of the paper.

| Image | Ê | n_near | Ê_MBR | Ẽ_MBR | R | Comp. | Axis of Ê | Axis of mean MBR |
|---|---|---|---|---|---|---|---|---|
| Gaussian-ramp ellipse | 1.4972 | 1 | 1.4949 | 1.4904 | 0.99 | 1 | 29.7° | 28.1° |
| fuzzy rectangle | 1.4944 | 1 | 1.4944 | 1.4942 | 1.00 | 1 | 60.0° | 60.0° |
| leaf photograph | 1.3935 | 1 | 1.3684 | 1.3710 | 0.75 | 13 237 | 93.5° | 90.3° |
| fuzzy cut square | 1.3180 | 1 | 1.0022 | 1.0022 | 1.00 | 1 | 30.2° | --- |
| double fuzzy cut square | 1.2599 | 2 | 1.1141 | 1.1141 | 1.00 | 1 | 158.4° | 0.0° |
| MRI slice | 1.1846 | 1 | 1.2494 | 5.5903 | 0.29 | 395 | 82.1° | --- |

Some notes on the table:
- **Double fuzzy cut square.** Its r(θ) has two maxima that differ by only 0.08%, so n_near = 2. The paper gives both long axes, 158.4° and 21.6°. The script reports the larger maximum.
- **MRI slice.** The script also finds 17 thin cuts (k = 234–250). Without them, Ẽ_MBR would be 1.358, as the paper states.

With other package versions, for example on Python 3.14, the last digit can differ.

## What the steps show for the MRI slice

**Why Ẽ_MBR is so large.** From grey level 234 to 250, each α-cut contains only 21 to 3 bright pixels. These pixels lie almost on one line, about 215 pixels long. The MBRs of these cuts are 2 to 5 pixels wide, so their aspect ratios are 41 to 108. You can see this in Step 4, both in the starred rows and as the spike in the middle plot, and Step 5b shows one such cut. These cuts dominate the mean of the ratios. In Ê_MBR they contribute only their side lengths, which hardly change l̄ and s̄.

**Why the mean MBR has no clear direction.** The long sides of the cut MBRs point in different directions at different grey levels: about 90° for most of the head, then 170°–176°, then 145° for the thin cuts. The bottom plot of Step 4 shows this. The circular mean has R = 0.29, so no direction is reported.

**The lowest cuts.** Faint background noise reaches grey level 1. The lowest cuts therefore cover almost the whole frame, and their MBR is the image frame itself. Step 3 (k = 1) and the first row of the table in Step 4 show this. The leaf photograph behaves the same way.

**Why Ê < Ê_MBR here.** The α-cuts of the MRI slice have many connected components and no common direction. So Theorem 3 of the paper does not apply, and Ê can be smaller than Ê_MBR.
