# Where Total Variation Improves Image Deblurring

Xiaoyu Hu, EN.520.658 Computational Imaging

This individual extension of the course group project compares quadratic-gradient Tikhonov and anisotropic total variation (TV) under the same simulated blur and noise. It examines where TV reduces error, how its gains vary by image, and whether they persist under new noise draws.

## Findings

- **Moon.** At noise standard deviation 0.05, TV gained 2.51 dB. The lowest-gradient 50% of pixels accounted for 12.25 of the 16.98 units of net squared-error reduction, or **72.1%**. On Page and Astronaut, the lower-gradient half improved while error increased in the remaining half.
- **15 held-out images.** TV gained **0.63 dB** on average at noise 0.01 and **0.84 dB** at 0.05, with PSNR wins on **9/15** and **8/15** images. Among the 12 added images at high noise, the mean was **+0.82 dB**, the median **−0.25 dB**, and TV won **5/12**. TV improved SSIM on 13/15 and 12/15 images at the two noise levels.
- **10 paired draws at high noise.** Mean TV PSNR gains and sample standard deviations were **2.486 ± 0.076 dB** on Moon, **0.143 ± 0.018 dB** on Page, and **0.086 ± 0.033 dB** on Astronaut. All thirty paired differences were positive.

![Moon reference, lowest-gradient pixel mask and signed squared-error difference](results/figures/moon_regions.png)

![Paired PSNR differences on 15 images at two noise levels](results/figures/held_out_psnr_differences.png)

## Protocol

The normalized 9 × 9 Gaussian kernel has standard deviation 1.5 pixels. Convolution and solver differences use periodic boundaries. Each scikit-image reference is converted to 256 × 256 grayscale and scaled to [0, 1]. A seeded PCG64 generator creates Gaussian noise at standard deviation 0.01 or 0.05. Both solvers use the same unclipped input. PSNR and SSIM use clipped images and data range 1. SSIM uses a 7 × 7 window.

Camera and Coins are the tuning images. Five logarithmically spaced weights per method and noise level produce 40 validation reconstructions. A weight wins by mean validation PSNR. The weights and solver settings are frozen before testing the three original and 12 additional images.

Tikhonov solves a quadratic objective by FFT. TV uses the same data term and sums absolute horizontal and vertical differences. Adaptive ADMM splits these differences from the image and stops after both residual checks pass. The numerical suite verifies direct circular convolution, both adjoints, the Tikhonov normal equation, and a separate 6 × 6 TV reference solution.

Regional analysis ranks gradient magnitude on the clean reference. Both methods use the same mask. Subtracting TV squared error from Tikhonov squared error gives signed contributions that add across pixels. Shares use the net reduction as denominator and can exceed 100% when one region offsets deterioration in another.

The test run has 60 reconstructions, and the repeat experiment adds 60. These results cover a curated image set, one known blur, periodic boundaries, and two known noise levels.

## Reproduce

Use Python 3.12. The example images come with the pinned scikit-image package.

~~~sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -W error -m imaging_study.checks
python -W error::RuntimeWarning -m imaging_study --output results_reproduction
~~~

Each run saves full-precision numbers, representative reconstruction arrays, and figures. The output directory must be new so earlier runs remain available.

## Files

[Final report (PDF)](output/pdf/Computational_Imaging_Final_Report.pdf) · [Presentation (PowerPoint)](docs/Computational_Imaging_Presentation.pptx) · [Speaking notes](docs/presentation_notes.md)

| Path | Contents |
| --- | --- |
| `imaging_study/` | Image manifest, solvers, experiment, checks, and plots |
| `results/held_out.csv` | Paired scores on the 30 image and noise conditions |
| `results/noise_repeats.csv` | The 30 paired high-noise draws |
| `results/regions.csv` | Regional errors and signed contributions at 40%, 50%, and 60% gradient splits |
| `results/frozen_settings.json` | Weights, seeds, solver settings, and package versions |
| `results/summary.json` | Aggregates and win counts |
| `results/figures/` | Reconstructions, error maps, paired differences, and convergence |
| `report/` | Editable report in the instructor's LaTeX template |
| `output/pdf/` | Compiled final report |
| `docs/` | Presentation and speaking notes |

Run `python scripts/report_values.py` to regenerate the report's numerical macros. From `report/`, compile with `tectonic main.tex` or run `pdflatex main.tex` twice. Relative paths point to the figures in `results/figures/`.

The original study was a course group project with Haoran Xu and Qiyue Tu. A teammate suggested the regional error decomposition. The methods draw on [Beck and Teboulle for TV restoration](https://doi.org/10.1109/TIP.2009.2028250) and [Boyd et al. for ADMM](https://web.stanford.edu/~boyd/papers/admm_distr_stats.html). Image credits are in the [scikit-image data documentation](https://scikit-image.org/docs/0.25.x/api/skimage.data.html).
