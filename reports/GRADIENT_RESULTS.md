# 合体前後の恒星集団と、出身銀河の情報が残る時間

工程5 Step 13–15、2026-12-31。 [図版 PDF（全3ページ）](../figures/gradients.pdf) · [集計と個別天体](../results/gradients/)

## 13　金属量の内外差は合流時に縮小する

TNG100-1 で合流から4 Gyrまで追えた141銀河の162合体を解析した。時刻0は合流が初めて記録された時点で、各時点の実際の経過時間は pre.csv と post.csv に記録した。同じ銀河の合体はまとめて再抽出した。追跡を継続できた標本での関連を調べる探索的解析である。

図1aでは、恒星半質量半径 R 内と R–2R の殻で質量加重平均恒星金属量を求め、中心と外側の比の常用対数を取った。[TNG カタログの定義](https://www.tng-project.org/data/docs/specifications/)に従い、殻の金属質量は累積量の差から計算した。約0.63 Gyr前から合流時までの変化は、合体群で平均 −0.0577 dex、対照群で −0.0025 dex。ペア差は **−0.0552 dex**（銀河単位の95%区間 −0.0677〜−0.0425）。これは銀河全体の金属量が下がったことを意味しない。

同じスナップショットで期間の前後0.3 Gyrを含め質量比0.1以上の合体が検出されない別の銀河を選んだ。合流前の対数恒星質量・金属量の内外差・対数比星形成率にそれぞれ0.15、0.10、0.60 dexの許容差を設定し、重複なしで161組（合体側140銀河）を対応付けた。初期の金属量差が平均0.0066 dex残るため、因果効果とは断定できない。詳細は [対応結果](../results/gradients/matched_summary.csv) と [合流前の推移](../results/gradients/trend_summary.csv)。

図1b,cでは、合体相手が恒星質量のピークに達した時点で双方の各2R内のガス質量を合計し、ガスと恒星の合計質量で割った。冷たいガスに限定していない。20%以上をガス多（108件）、未満をガス少（54件）とした。粒子から求める年齢差は0.5R内と R–2R の質量加重平均年齢の対数比で、各領域30粒子以上を要求した。合流時に中心の恒星質量のうち約0.63 Gyr前の基準時点以降に生まれた星は各群平均37.7%と7.3%だった。

合流前の恒星質量、合流時代、質量比を回帰で調整すると、年齢の内外差はガス多の方が2 Gyr後も小さい。ガス多からガス少を引いた値は −0.0356 dex（−0.0690〜−0.0023）。3 Gyr後は −0.0195 dex（−0.0499〜+0.0108）でゼロを含む。区間は銀河単位で3,000回再抽出し、同一指標の9時点について同時95%とした。全指標間の多重性は未調整。[同時区間](../results/gradients/bands.csv) · [ガス閾値10・20・30%の比較](../results/gradients/effects.csv)

補足解析では合流前の粒子が取得できた157件で、同じ0.5R内と R–2R の定義を合流前後に適用した。年齢の内外差の変化は平均 −0.081 dex（95%区間 −0.102〜−0.061）。合流前の各星の年齢だけを経過時間分増やす基準からのずれも −0.078 dex（−0.096〜−0.061）。星形成、星の移動、半径変化を含む。TNGから取得できなかった5件（HTTP 403）は補完せず、contrasts.csv の pre_Z 欠測から識別できる。主解析のカタログ金属量と合流後の年齢は162件すべてで利用できた。

## 14　星の出身を見分ける情報はガスの少ない合体で長く残る

図2では理想条件と模擬観測に共通の113件（ガス多64、ガス少49）で中心部の出身情報を追跡した。理想条件の4 Gyr時点の平均情報量を合流時の平均で割ると、ガス多、ガス少の順に、恒星密度37%・62%、金属量36%・59%、年齢21%・34%、視線速度10%・17%、速度分散22%・42%。個別銀河の合体を当てる正解率とは異なる。

[半減時間](../results/gradients/halftimes.csv)は平均が初期値の半分を最後に下回る時刻を線形補間した。ガス多の密度は0.26 Gyr（95%区間0.14〜3.94）、金属量は0.20 Gyr（0.13〜3.41）。ガス少では両方とも4 Gyr時点で半分を超え、右打ち切り（inf）。視線速度は最初の約0.15 Gyr以内に半減し、より細かい時刻は分解できない。模擬観測の最初の間隔は1 Gyr。

質量比、時代、恒星質量、初期情報量、半径、相手由来の星の粒子数を調整した4 Gyr後の金属量の群間差は理想条件で −8.88（−13.93〜−2.94）、模擬観測で −0.86（−1.42〜−0.21）。単位は0.001 bit、区間は各点の95%。模擬観測の密度の差はゼロを含む。[調整結果](../results/gradients/adjusted_memory.csv)

## 15　実銀河への移行では学習標本とのずれが大きい

図3は [MaNGA DR17 Pipe3D](https://www.sdss4.org/dr17/manga/manga-data/manga-pipe3d-value-added-catalog/) の127ファイバー標本（赤方偏移0.028〜0.046、対数恒星質量10.38〜11.4）。従来のテンプレートを除いた248観測から3秒角以内の重複を整理し、品質条件を満たす246天体を採用。中心2 kpcと2–4 kpcを比較した。TNG100の420銀河を各3方向に投影し、同一天体の投影を同じ分割に入れた。予測対象は過去2 Gyrの質量比1/4以上の合体。

実観測と模擬観測の識別AUCは9変数で0.993〜0.995、密度・年齢・金属量の内外差だけでも0.908〜0.928。これはデータの出所を見分ける性能である。模擬銀河内の合体検出AUCは内外差のみで0.672〜0.766だった。[9変数](../results/gradients/full_transfer.csv) · [内外差](../results/gradients/radial_transfer.csv)

学習標本内で自銀河を除いた第5近傍距離の95百分位を上限とした。両誤差設定で上限内に入るのは9変数で1件、内外差で79件。さらにロジスティック回帰とXGBoostの全4通りで上位20%に入る天体はどちらも0件。順位は較正済みの確率ではなく、合体がないとも言えない。[内外差の全順位](../results/gradients/radial_with_zoo.csv) · [9変数の全順位](../results/gradients/full_with_zoo.csv)

[Galaxy Zoo](https://www.sdss4.org/dr17/data_access/value-added-catalogs/?vac_id=galaxy-zoo-classifications-for-manga-galaxies) の形態指標と内外差モデルの平均順位のSpearman相関はGZ2で −0.150（62件、p=0.248）、GZDで +0.034（29件、p=0.861）。学習範囲内のGZ2では逆相関（16件、−0.522、未補正p=0.040）。検定数が多く、形態と過去2 Gyrの履歴も異なるため、独立な性能確認には至らない。[全照合結果](../results/gradients/zoo.csv)

次の検証では同じ模擬銀河を分光合成から恒星集団の推定まで通し、年齢と金属量の内外差がどこでずれるか測る。候補条件は維持する。

## 再計算

保存済みの data/gradients と results/gradients、工程5の元ツリー・追跡粒子・模擬観測・検出分割を復元し、GalaxyUnmixing で実行する。取得済みの pre.csv と manga.csv が入力標本を固定する。再取得する場合のみ grad_fetch.py に pre または manga を渡す。後者の再選定には隣接プロジェクト MergerTreeInfoLimit の manga_5k_ok.parquet が必要。

```sh
py=../MergerTreeInfoLimit/.venv/bin/python
uv pip install --python "$py" --target /tmp/obs46lib --no-deps astropy==8.0.3 astropy-iers-data==0.2026.12.28.0.32.20 pyerfa==2.0.1.5 pyyaml==6.0.5 packaging==26.4
export PYTHONPATH="/tmp/obs46lib:.ablation-libs:scripts"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
for step in post analysis controls matched memory manga rank zoo plot
do
  "$py" "scripts/grad_${step}.py" || exit 1
done
```

作図のみなら grad_plot.py を実行する。図1は matched_summary・effects・bands、図2は memory、図3は radial_with_zoo と data/gradients/projected の各CSVから再生成する。3ページの図版PDFを実寸で点検した。投稿原稿は未作成。
