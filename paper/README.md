# GalaxyUnmixing manuscript draft

[PDF](manuscript.pdf) · [Editable source](manuscript.tex) · [Study record](../reports/REFIT_RESULTS.md)

The draft focuses on changing the merger label at fixed simulated spectra and changing the estimator at fixed survey galaxies. It does not establish a calibrated merger probability for an observed galaxy.

## Reproduction

For a public checkout use [the release guide](../REPRODUCING.md). The following full-pipeline commands describe the original research workspace and require ancillary inputs.

Run from GalaxyUnmixing. Restore the earlier inputs described in SCENE_PROTOCOL.md and COMMON_METHOD.md. The new archive contains data/refit and results/refit. Keep archived inputs separate when testing a fresh download. The fetch and fit commands reuse files by name. To regenerate just the four figures and manuscript, start at refit_plot.py with the archived result tables.

```sh
export PYTHONPATH=/tmp/obs46lib:.ablation-libs:scripts
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
py=../MergerTreeInfoLimit/.venv/bin/python
"$py" scripts/refit_fetch.py
"$py" scripts/refit_fit.py
"$py" scripts/refit_eval.py
"$py" scripts/refit_checks.py
"$py" scripts/refit_coverage.py
"$py" scripts/refit_overlap.py
"$py" -m unittest discover -s scripts -p 'test*.py'
"$py" scripts/refit_plot.py
(cd paper && tectonic manuscript.tex)
```

The Python environment includes pPXF 9.7.0 and capfit 3.0.3. See ../COMMON_METHOD.md for installation. The checksums in observed.csv cover the retrieved compressed byte prefixes. The data archive holds aperture means and coverage, not full datacubes.

## Evidence and checks

- Figures 1 and 2 use summary.csv (selected), splits.csv (template). sensitivity.csv also resamples template assignments or selects a single view.
- Figure 3 uses summary.csv (paired and matched). The relaxed threshold check uses coverage.csv. The radial estimator contrast uses overlap.csv (radial, raw, model_difference).
- Figure 4 uses overlap.csv (mean) with the same stratified resampling as the earlier analysis. balance_inputs.csv provides the observed group means.
- The full suite passed 76 tests. All four figures were inspected in the eight-page PDF at physical size. The build had no unresolved citations, missing glyphs or overfull lines.
- Draft status only. Authorship, affiliations, funding, survey acknowledgements, conflicts, journal style and public release remain for submission preparation. AI assistance included analysis code, manuscript drafting and figure generation from measured data.
