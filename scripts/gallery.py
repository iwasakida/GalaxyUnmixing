"""Offline viewer for all projections, with direct links to full-resolution figures."""

import csv
import json

from dev import ROOT

rows = list(csv.DictReader((ROOT / "results/selection.csv").open()))
rows.sort(key=lambda r: float(r["M"]))
entries = [
    {
        "id": r["sid"],
        "m": round(float(r["M"]) / 1e10, 2),
        "fraction": round(float(r["D_over_M"]) * 100, 2),
        "unknown": round(float(r["unknown"]) * 100, 2),
        "status": r["decision"],
    }
    for r in rows
]
page = """<!doctype html>
<html lang="ja"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>合体した銀河の星は、今どこにあるか | TNG100-1</title>
<style>
*{box-sizing:border-box}body{margin:0 auto;max-width:1400px;background:#0b1322;color:#e9edf4;font:16px/1.65 system-ui,sans-serif}
header,footer{padding:1rem 4%}header{border-bottom:1px solid #29374c}
nav,fieldset{display:flex;flex-wrap:wrap;gap:.55rem;align-items:center}fieldset{padding:0;border:0;margin:0}
button,select{font:inherit;padding:.35em .85em;border:1px solid #596a80;border-radius:.35rem;color:inherit;background:#162339;cursor:pointer}
button[aria-pressed=true]{background:#43d6eb;color:#00151a;border-color:#43d6eb}
a{color:#93deed}nav a{margin-left:auto}img{width:100%;height:auto;display:block}p{margin:.7rem 0 0;color:#beccdd}
figure{margin:0}footer{font-size:14px}strong{color:#ffcb78}label{margin-right:.25rem}
@media(max-width:700px){body{font-size:14px}nav a{margin-left:0}button,select{padding:.4em .6em}}
</style>
<header><nav><label for="sid">銀河</label><select id="sid"></select>
<button id="prev" aria-label="前の銀河">←</button><button id="next" aria-label="次の銀河">→</button>
<fieldset aria-label="投影面"><button data-view="xy">XY</button><button data-view="yz">YZ</button><button data-view="zx">ZX</button></fieldset>
<a href="overview.png">20銀河の一覧</a></nav><p id="info" aria-live="polite"></p></header>
<figure><a id="full"><img id="map" width="1800" height="1080"></a></figure>
<footer>図を選ぶと原寸で開きます。投影面を切り替えても同じ星を表示します。主枝に直接合流した銀河とその祖先の星を、合流した銀河ごとにまとめました。星の形成直後の保存時点で所属を照合したシミュレーション上の分布です。未照合分は供給元に含めていません。</footer>
<script>
const samples=ENTRIES;
const select=document.getElementById('sid');
const plot=document.getElementById('map');
const buttons=document.querySelectorAll('button[data-view]');
for(const row of samples)select.add(new Option(row.id,row.id));
let view='xy';
function draw(){
 const row=samples[select.selectedIndex];
 const file=row.id+'_'+view+'.png';
 plot.src=file;
 plot.alt='銀河 '+row.id+' の '+view.toUpperCase()+' 投影における恒星の供給元と半径分布';
 document.getElementById('full').href=file;
 buttons.forEach(b=>b.setAttribute('aria-pressed',b.dataset.view===view));
 document.getElementById('info').textContent='球内恒星質量 '+row.m+' × 10¹⁰ 太陽質量　｜　合体由来 '+row.fraction+'%　｜　不明 '+row.unknown+'%'+(row.status==='coverage'?'　｜　照合基準未達・参考図':'');
}
function step(n){select.selectedIndex=(select.selectedIndex+n+samples.length)%samples.length;draw()}
select.onchange=draw;
document.getElementById('next').onclick=()=>step(1);
document.getElementById('prev').onclick=()=>step(-1);
buttons.forEach(b=>b.onclick=()=>{view=b.dataset.view;draw()});
select.value=samples.reduce((a,b)=>a.fraction>b.fraction?a:b).id;
draw();
</script></html>"""
figures = ROOT / "figures"
for row in entries:
    for plane in ["xy", "yz", "zx"]:
        assert (figures / f"{row['id']}_{plane}.png").is_file()
(figures / "index.html").write_text(page.replace("ENTRIES", json.dumps(entries)))
