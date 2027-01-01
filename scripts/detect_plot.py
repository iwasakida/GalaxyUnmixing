import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from detect_data import OUT, read
from memory_bits import FIELDS

plt.rcParams.update(
    {"font.family": "Hiragino Sans", "axes.unicode_minus": False, "font.size": 10}
)


def draw():
    fig, axes = plt.subplots(1, 3, figsize=(14, 5.3))
    fig.subplots_adjust(left=0.11, right=0.98, bottom=0.25, top=0.73, wspace=0.64)
    fig.text(
        0.03,
        0.91,
        "過去 2 Gyr の大規模合体をどこまで見分けられるか",
        fontsize=18,
        weight="bold",
    )
    fig.text(
        0.03,
        0.83,
        "左・中央は TNG100 の模擬観測 420 銀河（合体あり 71）。右は各シミュレーションで共通の銀河全体の物理量を使用。",
        color="#405773",
    )
    for ax in axes:
        ax.spines[["top", "left", "right"]].set_visible(False)
        ax.set_axisbelow(True)
        ax.tick_params(axis="y", length=0)
        ax.grid(axis="x", color="#e5eaf1")
        ax.set_ylim(-0.6, 4.65)
    a, b, c = axes

    def point(ax, row, y, scale=1, color="#007b70", key="value", prefix=""):
        v, l, h = [float(row[k]) * scale for k in [key, prefix + "lo", prefix + "hi"]]
        ax.errorbar(
            v, y, xerr=[[v - l], [h - v]], fmt="o", capsize=3, color=color, markersize=6
        )

    for k, model in enumerate(["LR", "XGB"]):
        col = ["#007b70", "#b84f22"][k]
        shift = 0.12 if k == 0 else -0.12
        for r in read(OUT / "detection.csv"):
            if r["model"] == model and r["metric"] == "auc" and r["label"] == "mu2":
                point(
                    a,
                    r,
                    4 - ["0", "means", "31", "sharp", "poor"].index(r["input"]) + shift,
                    color=col,
                )
        for r in read(OUT / "contribution.csv"):
            if r["model"] == model and r["field"] in FIELDS:
                point(
                    b, r, 4 - FIELDS.index(r["field"]) + shift, 1000, col, prefix="sim_"
                )
        sims = ["TNG100", "SIMBA", "Astrid", "Illustris-1", "TNG300"]
        for r in read(OUT / "cross.csv"):
            if r["model"] == model and r["inputs"] == "all" and r["task"] == "major2":
                point(
                    c, r, 4 - sims.index(r["simulation"]) + shift, color=col, key="auc"
                )
    a.set(
        yticks=range(5),
        yticklabels=[
            "低分解能・高誤差",
            "高分解能・低誤差",
            "標準の空間分布",
            "物理量の平均まで",
            "質量・サイズ",
        ],
        xlabel="AUROC",
        xlim=(0.40, 0.90),
    )
    b.set(
        yticks=range(5),
        yticklabels=["速度分散", "視線速度", "金属量", "恒星年齢", "恒星密度"],
        xlabel="対数損失の減少（0.001 bit）",
    )
    c.set(yticks=range(5), yticklabels=sims[::-1], xlabel="AUROC", xlim=(0.15, 1.02))
    for ax, title, x in zip(
        axes,
        ["観測条件と検出性能", "物理量ごとの寄与", "別標本への適用"],
        [0.5, 0, 0.5],
    ):
        ax.axvline(x, ls="--", lw=1, color="#546578")
        ax.set_title(title, pad=14, loc="left")
    fig.text(0.035, 0.105, "●  ロジスティック回帰", color="#007b70")
    fig.text(0.215, 0.105, "●  XGBoost", color="#b84f22")
    fig.text(
        0.035,
        0.042,
        "横線は 95% 区間。中央はモデルごとに 15 比較を同時補正。右の TNG100 は学習に使わなかった銀河。外部標本の合体数は 7〜36 件。",
        fontsize=9,
        color="#405773",
    )
    fig.savefig(OUT / "detection.png", dpi=180)


if __name__ == "__main__":
    draw()
