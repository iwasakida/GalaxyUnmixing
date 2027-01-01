"""Post-hoc empirical retention, crossing brackets and paired differences."""

import numpy as np
from memory_stats import holm
from track_fit import FIELDS, GRID, GROUPS, OUT, read, save


def run():
    data = read(OUT / "series.csv")
    rows = []
    comparisons = []
    crossings = []
    for win in (4, 8):
        series = {}
        grid = np.array(sorted(t for t in GRID if t <= win))
        for r in data:
            if float(r["lo"]) >= win and float(r["target"]) <= win:
                series.setdefault(r["donor"], []).append(r)
        seq = list(series.values())
        g = np.digitize([float(e[0]["mu"]) for e in seq], [0.25, 0.5])
        ids, ix = np.unique([e[0]["sid"] for e in seq], return_inverse=True)
        rng = np.random.default_rng(482 + win)
        weights = rng.multinomial(len(ids), np.full(len(ids), 1 / len(ids)), size=5000)[
            :, ix
        ]
        for method in ("split", "same", "open"):
            for field in FIELDS:
                y = np.array([[float(r[method + "_" + field]) for r in e] for e in seq])
                results = []
                for j, group in enumerate(GROUPS):
                    w = np.vstack([np.ones((1, (g == j).sum())), weights[:, g == j]])
                    m = w @ y[g == j]
                    assert np.all(m[:, 0] > 0)
                    r = m / m[:, :1]
                    results.append(r)
                    info = {
                        "window": win,
                        "method": method,
                        "field": field,
                        "group": group,
                    }
                    for k, t in enumerate(grid):
                        lo, hi = np.quantile(r[1:, k], [0.025, 0.975])
                        rows.append(
                            {
                                **info,
                                "target": t,
                                "fraction": r[0, k],
                                "low": lo,
                                "high": hi,
                            }
                        )
                    cross = np.flatnonzero(r[0] <= 0.5)
                    crossings.append(
                        {
                            **info,
                            "previous": grid[cross[0] - 1] if len(cross) else "",
                            "by": grid[cross[0]] if len(cross) else "",
                            "bootstrap_cross_fraction": np.mean(
                                np.any(r[1:] <= 0.5, axis=1)
                            ),
                        }
                    )
                for k in range(1, len(grid)):
                    delta = results[2][:, k] - results[0][:, k]
                    lo, hi = np.quantile(delta[1:], [0.025, 0.975])
                    p = (
                        2
                        * (1 + min((delta[1:] <= 0).sum(), (delta[1:] >= 0).sum()))
                        / len(delta)
                    )
                    comparisons.append(
                        {
                            "window": win,
                            "method": method,
                            "field": field,
                            "target": grid[k],
                            "high_minus_low": delta[0],
                            "lo": lo,
                            "hi": hi,
                            "tail": min(1, p),
                            "holm_tail": "",
                        }
                    )
    main = [r for r in comparisons if r["window"] == 4 and r["method"] == "split"]
    for r, adj in zip(main, holm([r["tail"] for r in main])):
        r["holm_tail"] = adj
    save(OUT / "retention.csv", rows)
    save(OUT / "crossings.csv", crossings)
    save(OUT / "ratio_difference.csv", comparisons)


if __name__ == "__main__":
    run()
