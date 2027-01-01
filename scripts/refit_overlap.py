"""Repeat the earlier overlap diagnostic on fixed-aperture DR17 spectra."""

import pandas as pd
from refit_fetch import OUT, ROOT
from reversal_balance import study


def run():
    t = (
        pd.read_csv(OUT / "observed.csv")
        .query("quality")
        .merge(
            pd.read_csv(ROOT / "data/reversal/main.csv")[
                ["plateifu", "ha_in", "ha_out", "sersic", "psf_over_re"]
            ],
            on="plateifu",
            validate="1:1",
        )
    )
    assert len(t) == 371
    rows = study(t, "major_post", "mean", ["ppxf", "fixed"]) + study(
        t, "major_post", "radial", ["gradient", "ffgrad"]
    )
    pd.DataFrame(rows).to_csv(OUT / "overlap.csv", index=False)
    t.groupby("major_post")[
        ["logM", "z", "ba", "psf_over_re", "ha_in", "ha_out", "sersic", "ppxf", "fixed"]
    ].mean().to_csv(OUT / "balance_inputs.csv")


if __name__ == "__main__":
    run()
