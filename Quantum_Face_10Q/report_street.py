import csv,base64,json
from pathlib import Path
d=Path("Sydney_v2")
rows=sorted(csv.DictReader((d/'review_results.csv').open()),key=lambda r:int(r['sample']))
items=[]
for row in rows:
    i=int(row['sample'])-1
    a,b=[int(row[k]) for k in ('old_accept','new_accept')]
    sec=int(row['frame'])/60
    label=row['visual_label']
    items.append(f"""<article data-status="{label}" data-change="{a}{b}"><div class="pic" style="background-position:-{82*(i%10)}px -{96*(i//10)}px"></div>
    <span>#{i+1} &nbsp; {label}</span><b class="v{a}">{'Accept' if a else 'Reject'}</b> &rarr; <b class="v{b}">{'Accept' if b else 'Reject'}</b><br>
    <a href="Sydney-street.mp4#t={max(0,sec-.15):.2f}">{int(sec//60):02d}:{sec%60:05.2f}</a></article>""")
doc="""<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>Sydney • 10-qubit comparison</title>
<style>
body{margin:36px auto;padding:0 20px;max-width:1080px;background:#f6f5ef;color:#1f303d;font:16px/1.5 system-ui}h1,h2{letter-spacing:-.04em;line-height:1.2}p{max-width:850px}a,.v1{color:#12644d}.v0{color:#a44617}section{display:grid;grid-template-columns:repeat(auto-fill,minmax(154px,1fr));gap:10px}article{padding:12px;background:white;text-align:center;font-size:14px;border-radius:10px}span{display:block;color:#49565b;margin:6px}.pic{margin:auto;width:80px;height:80px;background-image:url(data:image/jpeg;base64,IMG)}select{margin:8px 6px 14px 0;border-radius:6px;padding:9px;font-size:15px}th,td{text-align:left;padding:8px;border-bottom:1px solid #ccd3ce}table{width:100%;max-width:700px;border-collapse:collapse}
</style><p>SYDNEY &nbsp; / &nbsp; GEORGE STREET &nbsp; / &nbsp; 60 FPS</p>
<h1>Which faces did the revised model recover?</h1>
<p><a href="Sydney-street.mp4">Watch the annotated video</a> &nbsp; · &nbsp; <a href="detections.csv">Candidate data</a> &nbsp; · &nbsp; <a href="frames.csv">Frame counts</a></p>
<table><tr><th>Measure</th><th>Original</th><th>Revised</th></tr>
<tr><td>Sydney candidates accepted</td><td>19,385 / 37,106</td><td>36,690 / 37,106</td></tr>
<tr><td>Visible faces accepted in spot check</td><td>31 / 74</td><td>73 / 74</td></tr>
<tr><td>Backgrounds accepted in spot check</td><td>2 / 6</td><td>4 / 6</td></tr>
<tr><td>WIDER held-out faces accepted</td><td>1,183 / 1,998</td><td>1,794 / 1,998</td></tr>
<tr><td>WIDER held-out backgrounds accepted</td><td>549 / 1,998</td><td>98 / 1,998</td></tr></table>
<p>Both versions used the same YuNet boxes and tracking thresholds. The revised model normalizes each crop and learns ten rotation angles with a small convolutional encoder trained jointly with the 10-qubit circuit on WIDER FACE. Sydney footage was reserved for testing. The Radeon simulated the circuit via OpenCL.</p>
<p>The background crops in WIDER were sampled outside annotated faces. YuNet's mistakes can be much harder to reject. The Sydney counts include repeated sightings. No labels are available for faces YuNet missed. The video ends at the last intact picture. The original contains a damaged final frame and an audio-only tail.</p>
<h2>Review the 125 sampled crops</h2>
<p>Five random tracks per minute with detections, one random crop per track. I assigned visual labels before checking predictions. I excluded 45 ambiguous crops from the face and background comparison. This small review is descriptive. Each arrow goes from the old to the new decision. Select a timestamp to see the scene.</p>
<select id="label" aria-label="Visual label"><option value="">All visual labels</option><option>visible face</option><option>background</option><option>uncertain</option></select>
<select id="decision" aria-label="Decision change"><option value="">All decisions</option><option value="01">Reject to accept</option><option value="10">Accept to reject</option><option value="00">Both reject</option><option value="11">Both accept</option></select>
<output id="count">125 crops</output><section>CARDS</section>
<script>
const a=document.querySelector('#label'),b=document.querySelector('#decision');
function update(){let n=0;for(const e of document.querySelectorAll('article')){e.hidden=!!((a.value&&a.value!==e.dataset.status)||(b.value&&b.value!==e.dataset.change));if(!e.hidden)n++}document.querySelector('#count').textContent=n+' crops'}
a.onchange=b.onchange=update
</script>"""
assert len(items)==125
(d/'comparison.html').write_text(doc.replace('IMG',base64.b64encode((d/'review.jpg').read_bytes()).decode()).replace('CARDS',''.join(items)),encoding='utf8')
