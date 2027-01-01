# GalaxyUnmixing
**English** | [日本語 (Japanese)](README.ja.md)

> [**Read the manuscript PDF**](paper/manuscript.pdf) · [LaTeX](paper/manuscript.tex) · [Figures](paper/figures/) · [Results](reports/README.md) · [Reproduce the analysis](REPRODUCING.md)

**Image selection weakens the link between intermediate-age stars and recent major mergers in IllustrisTNG**  
Research draft · January 2027 · Not peer reviewed

![Two image classes contain different mixtures of merger histories, reducing the measured stellar mass contrast.](paper/figures/mixture.png)

Can a spectrum tell us whether a galaxy underwent a major merger? We changed the merger label while holding simulated spectra fixed, then changed the spectral estimator while holding observed galaxies fixed. The signal depends on how we define the comparison groups.

## Key Findings

1. **Image selection mixes histories.** Of 420 TNG100-1 galaxies, 277 contributed 565 classified projections. A major merger within 2 Gyr (stellar mass ratio ≥ 1/4) occurred in 69 of 400 image post-merger views and 7 of 165 control views. Switching labels reduced the mass-fraction contrast by 4.61 percentage points (95% interval for the change −7.46 to −1.89).
2. **The evaluation target changes the measured accuracy.** On those same views the XGBoost ROC area fell from 0.748 to 0.606. The paired change was −0.142 (−0.243 to −0.038). Resampling observing templates as well as host galaxies widened the interval to −0.312 to +0.037.
3. **The observed association depends on sample composition.** Both estimators found a lower intermediate-age fraction in image post-mergers. With current activity, morphology and four other properties balanced, the pPXF contrast narrowed to −1.91 points (−6.95 to +3.15). Effective sample sizes fell to 45.7 and 28.8.

| Sample and grouping | Positive / control | Difference in 1–3 Gyr mass fraction (percentage points) | 95% bootstrap interval |
|---|---:|---:|---:|
| TNG history, pPXF | 76 / 489 views | +5.79 | +2.86 to +8.93 |
| TNG image, pPXF | 400 / 165 views | +1.18 | −0.23 to +2.53 |
| MaNGA catalogue, FIREFLY | 274 / 97 galaxies | −8.83 | −10.91 to −6.74 |
| MaNGA catalogue, pPXF | 274 / 97 galaxies | −11.04 | −14.11 to −8.27 |

The difference is the merger group mean minus the control mean, averaging 0–2 and 2–4 kpc equally. We resampled galaxies with all their projections. Of 377 observed galaxies, 371 passed both aperture cuts. The simulation uses an approximation to the imaging classifier. The survey has no tree-based ground truth. These scores cannot establish an individual galaxy’s merger probability.

![Observed contrasts by aperture and selection using two stellar population estimators.](paper/figures/refit.png)

## Repository structure and reproduction

| Path | Contents |
|---|---|
| [paper/](paper/) | Draft PDF, editable LaTeX, four figures |
| [reports/](reports/README.md) | Experiment history, protocols and Japanese reports |
| [results/refit/](results/refit/) | Per-view and per-galaxy measurements, model scores and uncertainty estimates |
| [scripts/](scripts/) | Analysis, validation and plotting code |

Run `python scripts/check_release.py` with Python 3 to check the principal estimates without downloads. See [reproduction instructions](REPRODUCING.md) for the figures, manuscript and input requirements. Raw simulation particles, survey cubes and training caches are excluded.
