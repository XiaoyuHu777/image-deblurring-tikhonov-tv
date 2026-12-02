# Presentation notes

The 12-slide talk is designed for roughly 16 minutes, plus discussion. The first eight slides establish the experimental question, the comparison, and the Moon error decomposition. The final four report the 15-image test, the paired noise repeats, the Astronaut crops, and the limits.

| Slide | Time | Speaking cue |
| --- | ---: | --- |
| 1 | 0:35 | Introduce the individual extension and credit the original group work. |
| 2 | 1:00 | Explain why the spatial contribution, repeatability, and test-set breadth are different questions. |
| 3 | 1:30 | Show how each known blur and noise realization produces a shared input. |
| 4 | 1:45 | Compare one unit jump and four quarter steps under both penalties. |
| 5 | 1:30 | Walk through the FFT normal equation, the ADMM split, and the independent solver checks. |
| 6 | 1:20 | Define the tuning images, five-candidate grids, and four frozen weights. |
| 7 | 1:25 | Compare the original three high-noise outcomes. Point out the large gain on Moon. |
| 8 | 1:50 | Point to the reference-defined mask. Explain 12.245 of 16.977 squared-error units and the 72.1% share. |
| 9 | 1:40 | Use the zero line to distinguish improvements from reversals. Compare the added images' positive mean with their negative median at high noise. |
| 10 | 1:25 | Read each dot as a paired draw and each diamond as a per-image mean. Explain the scale change in the right panel. |
| 11 | 1:15 | Contrast the full-image score with local staircase artifacts and flattened texture. |
| 12 | 1:10 | State the conclusions for this blur and data set, then invite questions. |

## Questions to expect

**Why do regional shares use squared error?** Squared errors add across pixel subsets. PSNR is logarithmic. The 72.1% figure refers to the total squared-error drop on Moon for one high-noise case.

**Why can a region contribute over 100%?** The denominator is the net improvement. On Page and Astronaut, squared error improves in the smoother half and worsens in the other half. The negative contribution reduces the net gain.

**How many independent test images are there?** Fifteen. The two noise levels are conditions on each image, and the ten repeat draws on each original image measure sensitivity to noise rather than expanding the image sample.

**Why can the mean and median tell different stories?** Clock and Horse yield large improvements under high noise. Seven of the twelve added images have negative differences. Reporting paired win counts and the median makes that concentration visible.

**What did adaptive rho change?** It changes the ADMM iteration behavior. The objective's regularization strength is lambda, which stays fixed for each method and noise level.

**What would make this a broader benchmark?** Choose a target population, draw more images from it, and compare more blur kernels and boundary assumptions. The current study isolates a single known Gaussian blur.
