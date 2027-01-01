import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from cap_eval import NAMES, OUT, read


def draw():
    plt.rcParams.update(
        {"font.family": "Hiragino Sans", "axes.unicode_minus": False, "font.size": 10}
    )
    fig, axes = plt.subplots(1, 2, figsize=(11.7, 5.1))
    fig.subplots_adjust(left=0.15, right=0.97, top=0.73, bottom=0.23, wspace=0.28)
    fig.text(
        0.04, 0.91, "合体時期の推定精度と質量比の予測区間", fontsize=17, weight="bold"
    )
    fig.text(
        0.04,
        0.83,
        "141 銀河・162 合体   /   銀河単位の 5 分割検証   /   ぼけ幅 1.8 kpc・測定誤差 1 倍",
        color="#43556b",
    )

    def ref(name):
        return [
            r
            for r in read(OUT / f"{name}.csv")
            if float(r["fwhm"]) == 1.8 and float(r["error"]) == 1
        ]

    data = {r["model"]: r for r in ref("comparison") if r["metric"] == "mae"}
    a = axes[0]
    for i, name in enumerate(NAMES):
        m, l, h = [float(data[name][k]) for k in ["value", "lo", "hi"]]
        a.errorbar(
            m,
            4 - i,
            xerr=[[m - l], [h - m]],
            fmt="o",
            ms=7,
            capsize=4,
            color=["#64748b", "#537bbb", "#008470", "#955085", "#b74d1f"][i],
        )
        a.text(h + 0.008, 4 - i, f"{m:.3f}", va="center")
    a.set(
        yticks=range(5),
        yticklabels=[
            "条件付き Flow",
            "CNN",
            "XGBoost",
            "Random Forest",
            "ロジスティック回帰",
        ],
        xlim=(0.55, 0.86),
        ylim=(-0.6, 4.6),
        xlabel="平均絶対誤差（Gyr）",
    )
    a.set_title("合体時期の推定誤差   ↓", loc="left", pad=12)
    b = axes[1]
    values = [
        float(r["value"]) * 100 for r in ref("calibration") if r["metric"] == "cover90"
    ]
    values.insert(
        1,
        next(
            float(r["value"]) * 100
            for r in ref("nested")
            if r["metric"] == "coverage" and r["level"] == "0.9"
        ),
    )
    b.barh([2, 1, 0], values, color=["#b74d1f", "#008470", "#64748b"], height=0.54)
    b.axvline(90, color="#1e293b", ls="--", lw=1)
    for i, (val, label) in enumerate(
        zip(values, ["Flow 補正前", "Flow 補正後", "訓練標本の分布"])
    ):
        b.text(4, 2 - i, label, color="white", va="center")
        b.text(
            val - 4,
            2 - i,
            f"{val:.1f}%",
            ha="right",
            va="center",
            color="white",
            weight="bold",
        )
    b.set(yticks=[], xlim=(0, 100), xlabel="実際の質量比が予測区間に入った割合（%）")
    b.set_title("質量比の 90% 予測区間", loc="left", pad=12)
    for ax in axes:
        ax.set_axisbelow(True)
        ax.grid(axis="x", color="#e1e8ef")
        ax.spines[["top", "left", "right"]].set_visible(False)
    fig.text(
        0.04,
        0.055,
        "左の横線はモデルごとの 95% 区間。右の破線は目標の 90%。補正で区間の平均幅は 0.602 から 0.778 に広がった。",
        fontsize=9,
        color="#43556b",
    )
    fig.savefig(OUT / "capacity.png", dpi=180)


if __name__ == "__main__":
    draw()
