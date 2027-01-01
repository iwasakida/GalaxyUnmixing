# Reproduction guide / 再現手順

[Paper](paper/manuscript.pdf) · [English](README.md) · [日本語](README.ja.md)

## Verify the public measurements

From the repository root, use Python 3.10 or newer. The first command uses only the standard library. It checks sample sizes, aperture averages, mean contrasts and tie-aware ROC areas using the published rows. It does not fit a model. The tolerance for mean classifier scores is 0.000001 percentage points to allow for decimal serialization.

```sh
python3 scripts/check_release.py
python3 -m venv .venv
. .venv/bin/activate
python -m pip install numpy pandas matplotlib
python scripts/refit_plot.py
(cd paper && tectonic manuscript.tex)
```

[Tectonic](https://tectonic-typesetting.github.io/) is needed only for the final command. The manuscript is a research draft. The availability statement dates to manuscript preparation. This repository now distributes analysis code and derived results.

## Trace the figures

| Figure | Source under [results/refit/](results/refit/) | Population |
|---|---|---|
| 1. History mixing | summary.csv, sim.csv | 565 classified projections, 277 hosts |
| 2. Target and radial information | summary.csv, splits.csv, sensitivity.csv | Same views, 20 template partitions |
| 3. Two spectral estimators | observed.csv, summary.csv, pairs_major_post.csv | 371 galaxies, 95 matched pairs |
| 4. Overlap weighting | overlap.csv, balance_inputs.csv | 274 catalogue post-mergers and 97 controls |

The simulated table contains all 1,260 views. Require a nonempty image label for the paired comparison. Use the quality column for the survey sample. Fractions are stored on a 0–1 scale. Summary differences multiply the positive minus control mean by 100. The score field stores model predictions, not stellar fractions. Standard intervals resample entire galaxies 4,000 times. The overlap analysis refits the weights in 2,000 stratified resamples.

## Full pipeline and external inputs

The [analysis history](reports/README.md) and [workspace commands](paper/README.md) document the original experiments. Survey inputs come from [SDSS DR17](https://data.sdss.org/sas/dr17/manga/spectro/redux/v3_1_1/), [FIREFLY](https://arxiv.org/abs/2202.04082), [morphology data](https://zenodo.org/records/7438610) and [MaNGA merger probabilities](https://arxiv.org/abs/2404.14490). Simulation inputs come from [IllustrisTNG](https://www.tng-project.org/data/). Set TNG_API_KEY in your environment for authenticated downloads. Keep credentials out of Git.

Raw data, large intermediate products, per-object working files and trained weights are excluded. Full refitting and the development tests require additional data caches and sibling project inputs described in the [observing protocol](reports/SCENE_PROTOCOL.md) and [spectral methods](reports/COMMON_METHOD.md). Paths in historical notes refer to the original workspace. The public commands above reproduce the main checks, figures and PDF directly from released tables.

## 日本語

最初のコマンドはPython標準ライブラリだけで標本数・内外平均・群間差・AUCを検算します。続くコマンドで論文図4点を再生成し、Tectonicで原稿を組版できます。模擬銀河は image 列が空でない投影、実銀河は quality が真の行が主比較の対象です。元の粒子・分光データや学習キャッシュは含みません。全工程の再実行には、各レポートに記載した外部入力が必要です。
