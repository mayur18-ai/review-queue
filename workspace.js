const paths={
 grid:'<rect x="3" y="3" width="7" height="7" rx="1.5"/><rect x="14" y="3" width="7" height="7" rx="1.5"/><rect x="3" y="14" width="7" height="7" rx="1.5"/><rect x="14" y="14" width="7" height="7" rx="1.5"/>',
 cases:'<rect x="3" y="4" width="18" height="16" rx="3"/><path d="M3 9h18M8 9v11"/>',
 chart:'<path d="M3 3v18h18M8 16v-4m5 4V5m5 11V9"/>',
 scale:'<path d="M12 3v18M6 21h12M3 7l9-2 9 2M5 7l-3 8q3 3 6 0L5 7zm14 0-3 8q3 3 6 0L19 7z"/>',
 book:'<path d="M12 6Q7 3 2 5v14q5-2 10 1 5-3 10-1V5q-5-2-10 1v14"/>',
 code:'<path d="m7 7-5 5 5 5m10-10 5 5-5 5M14 4l-4 16"/>',
 db:'<ellipse cx="12" cy="5" rx="9" ry="3"/><path d="M3 5v14a9 3 0 0 0 18 0V5M3 12a9 3 0 0 0 18 0"/>',
 calendar:'<rect x="3" y="5" width="18" height="16" rx="3"/><path d="M3 10h18M7 3v4m10-4v4"/>',
 download:'<path d="M12 3v11m-4-4 4 4 4-4M4 15v4a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2v-4"/>',
 help:'<circle cx="12" cy="12" r="9"/><path d="M9.4 9a2.7 2.7 0 1 1 4 2.35Q12 12 12 13.5M12 17h.01"/>',
 shield:'<path d="M12 2 3.5 6v5q0 7 8.5 11 8.5-4 8.5-11V6zM8 12l3 3 5-6"/>',
 check:'<rect x="4" y="5" width="16" height="17" rx="3"/><rect x="8" y="2" width="8" height="5" rx="2" fill="white"/><path d="m8 14 3 3 5-6"/>',
 warn:'<path d="M10 4q2-3 4 0l8 14q1 3-2 3H4q-3 0-2-3zM12 9v5m0 3h.01"/>',
 missed:'<circle cx="12" cy="12" r="9"/><path d="m9 9 6 6m0-6-6 6"/>',
 tune:'<path d="M3 7h5m4 0h9M3 17h10m4 0h4"/><circle cx="10" cy="7" r="2.3"/><circle cx="15" cy="17" r="2.3"/>',
 lock:'<rect x="5" y="10" width="14" height="11" rx="2"/><path d="M8 10V7a4 4 0 0 1 8 0v3M12 14v3"/>'
};
function icon(name){return '<svg class="ico" viewBox="0 0 24 24" aria-hidden="true">'+paths[name]+'</svg>'}
document.querySelectorAll('[data-icon]').forEach(e=>e.insertAdjacentHTML('afterbegin',icon(e.dataset.icon)));
function mesh(){
 let lines='';
 for(let j=0;j<35;j++)lines+='<path d="M-30 '+(165+j*2)+' C60 '+(20+j*5)+' 115 '+(280-j*1.8)+' 195 '+(108+j*2.6)+' S320 '+(80+j*2)+' 390 '+(j*5-15)+'"/>';
 return '<svg viewBox="0 0 360 270" preserveAspectRatio="none" fill="none" stroke="currentColor" stroke-width="0.9" aria-hidden="true">'+lines+'</svg>';
}
$('mesh').innerHTML=mesh();
const titles={overview:['Fraud overview','Monitor detection performance as you adjust review capacity.'],cases:['Case explorer','Inspect a prediction and compare it with the recorded outcome.'],models:['Model comparison','Compare the two rankings at equal review capacity.'],audit:['Fairness audit','Check how often each age group was flagged on the final test.']};
const curves=report.models, bands=Object.keys(curves.lightgbm.curve).map(Number);
const test=finalReport.models;
const options={tp:'Fraud caught',recall:'Recall',precision:'Precision',fp:'False alarms'};
const display=(x,key)=>['precision','recall','fpr'].includes(key)?pct(x):num(x);
const view=$('analytics');
let screen='overview', metric='tp', auditMetric='fpr', loadPromise, testView=true;

function cards(){
 const d=stats();
 const labels=[['k','Reviewed','check','violet','of '+num(N)+' applications'],['tp','Fraud caught','shield','mint',pct(d.recall)+' recall'],['fp','False alarms','warn','gold',pct(d.precision)+' precision'],['fn','Fraud missed','missed','rose','of '+num(report.positives)+' fraud cases']];
 return '<div class="kpis">'+labels.map(([key,label,ic,color,desc])=>{
  const v=bands.map(b=>curves[kind].curve[b][key]),lo=Math.min(...v),hi=Math.max(...v);
  const bars=v.map((y,i)=>'<rect x="'+(i*7)+'" width="4.7" rx="1.8" height="'+(6+24*(y-lo)/(hi-lo))+'" y="'+(26-24*(y-lo)/(hi-lo))+'" opacity="'+(bands[i]===budget?1:.26)+'"/>').join('');
  return '<div class="card kpi '+color+'"><div class="kLabel"><span>'+icon(ic)+'</span>'+label+'</div><div class="line"><strong>'+num(d[key])+'</strong><svg class="spark" viewBox="0 0 68 34" role="img" aria-label="'+label+' as capacity rises from 0.5 to 5 percent">'+bars+'</svg></div><small>'+desc+'</small></div>';
 }).join('')+'</div>';
}
function switcher(which){
 return '<div class="switch" role="group" aria-label="Choose model">'+Object.entries(names).map(([k,label])=>'<button data-choice="'+k+'" aria-pressed="'+(k===kind)+'">'+(which==='short' && k==='logistic'?'Logistic':label)+'</button>').join('')+'</div>';
}
function chartBox(){
 return '<section class="card trend"><div class="line"><h2>Detection by capacity</h2><select id="metric" aria-label="Chart metric">'+Object.entries(options).map(([key,l])=>'<option value="'+key+'" '+(metric===key?'selected':'')+'>'+l+'</option>').join('')+'</select></div><div class="series"><span>LightGBM</span><span>Logistic regression</span></div><div id="plot" aria-label="Select a review capacity on the line chart"><svg id="graph"></svg><div id="hint" hidden></div></div></section>';
}
function draw(){
 if(!$('plot'))return;
 const w=$('plot').clientWidth,h=$('plot').clientHeight;
 const percent=['recall','precision'].includes(metric);
 const peak=Math.max(...Object.values(curves).flatMap(m=>bands.map(b=>m.curve[b][metric])));
 const step=percent ? (peak>0.4 ? 0.125 : 0.1) : peak>1000 ? 1250 : 175;
 const limit=step*4, pad=percent?42:peak>1000?49:39;
 const x=b=>pad+(b-50)*(w-pad-20)/450,y=n=>h-33-n*(h-52)/limit;
 const points=key=>bands.map(b=>[x(b),y(curves[key].curve[b][metric])]);
 let s='<defs><linearGradient id="tint" x2="0" y2="1"><stop stop-color="#7964ff" stop-opacity=".22"/><stop offset="1" stop-color="#7964ff" stop-opacity=".015"/></linearGradient></defs>';
 for(let j=0;j<=4;j++){
  let v=j*step;
  s+='<path class="gridline" d="M'+pad+' '+y(v)+'H'+(w-20)+'"/><text x="'+(pad-9)+'" y="'+(y(v)+4)+'" text-anchor="end">'+(percent?Number((v*100).toFixed(1))+'%':num(v))+'</text>';
 }
 for(const b of bands){
  if(w<450 && b%100)continue;
  s+='<text x="'+x(b)+'" y="'+(h-7)+'" text-anchor="middle" '+(b===budget?'class="now"':'')+'>'+b/100+'%</text>';
 }
 s+='<path fill="url(#tint)" d="M'+points('lightgbm').join(' L')+'L'+x(500)+' '+y(0)+'H'+pad+'Z"/>';
 s+='<path stroke="#9788fc" stroke-dasharray="4 4" d="M'+x(budget)+' 15V'+y(0)+'"/>';
 for(const [key,c] of [['logistic','#009d88'],['lightgbm','#6953e7']]){
  const coords=points(key);
  s+='<polyline fill="none" stroke="'+c+'" points="'+coords.join(' ')+'" stroke-width="3" stroke-linejoin="round" stroke-linecap="round"/>';
  coords.forEach(([cx,cy],j)=>{
   if(bands[j]===budget)s+='<circle cx="'+cx+'" cy="'+cy+'" r="10" fill="'+c+'" opacity=".13"/>';
   s+='<circle cx="'+cx+'" cy="'+cy+'" r="'+(bands[j]===budget?5:3.1)+'" stroke="#fff" stroke-width="1.6" fill="'+c+'"/>';
  });
 }
 $('graph').innerHTML=s;
 const nearest=e=>bands[Math.min(9,Math.max(0,Math.round((e.clientX-$('plot').getBoundingClientRect().left-pad)*9/(w-pad-20))))];
 $('plot').onpointermove=e=>{
  const b=nearest(e),h=$('hint');
  h.hidden=false;h.style.left=Math.max(0,Math.min(w-190,x(b)-85))+'px';
  h.innerHTML='<b>'+b/100+'% capacity</b>'+Object.keys(names).map(k=>'<div>'+names[k]+' <strong>'+display(curves[k].curve[b][metric],metric)+'</strong></div>').join('');
 };
 $('plot').onpointerleave=()=>$('hint').hidden=true;
 $('plot').onclick=e=>setBudget(nearest(e));
}
function diffText(){
 const delta=stats().tp-curves[otherKind()].curve[budget].tp;
 return '<b>'+Math.abs(delta)+(delta>=0?' more':' fewer')+'</b> fraud cases caught than '+names[otherKind()]+' at the same budget.';
}
function controls(){
 return '<section class="policy"><div class="weave">'+mesh()+'</div><div class="controlBody"><h2>'+icon('tune')+' Review capacity</h2><div class="amountRow"><output id="budgetOut" for="homeBudget">'+budget/100+'%</output><span id="slots">'+num(stats().k)+' reviews</span></div><input id="homeBudget" aria-label="Review capacity" type="range" min="50" max="500" step="50" value="'+budget+'"><div class="line ticks"><span>0.5%</span><span>5%</span></div>'+switcher('short')+'<p id="diff">'+diffText()+'</p></div></section>';
}
function table(){
 return '<section class="card priority"><div class="line sectionTitle"><h2>Highest-risk applications</h2><a class="viewAll" href="#cases">View all cases</a></div><div class="scroller"><table><thead><tr><th>Rank</th><th>Case ID</th><th>Risk score</th><th>Largest influence</th><th>Outcome</th><th>Review</th></tr></thead><tbody>'+samples[kind].map(([id,score,key,label],idx)=>'<tr><td>'+String(idx+1).padStart(2,'0')+'</td><td><a href="#cases/'+id+'">#'+id+'</a></td><td><span class="riskbar"><span style="width:'+score*100+'%"></span></span>'+pct(score)+'</td><td>'+fields[key]+'</td><td><span class="badge '+(label?'good':'warn')+'">'+(label?'Caught fraud':'False alarm')+'</span></td><td><a class="detailLink" href="#cases/'+id+'">Explain</a></td></tr>').join('')+'</tbody></table></div></section>';
}
function overview(){
 view.innerHTML=cards()+'<div class="pair">'+chartBox()+controls()+'</div>'+table();
 bind();
}
function bind(){
 document.querySelectorAll('[data-choice]').forEach(btn=>btn.onclick=()=>{kind=btn.dataset.choice;paint()});
 if($('metric')){
  $('metric').onchange=e=>{metric=e.target.value;draw()};
  $('homeBudget').oninput=e=>setBudget(Number(e.target.value));
  setBudget(budget);
 }
}
function setBudget(value){
 budget=value;
 $('homeBudget').value=budget;
 $('homeBudget').style.setProperty('--portion',((budget-50)/450*100)+'%');
 $('homeBudget').setAttribute('aria-valuetext',budget/100+'%');
 $('budgetOut').textContent=budget/100+'%';
 $('slots').textContent=num(stats().k)+' reviews';
 $('diff').innerHTML=diffText();
 if(view.querySelector('.kpis'))view.querySelector('.kpis').outerHTML=cards();
 if($('modelTable'))$('modelTable').innerHTML=compareTable();
 draw();
}
function comparisonRows(){
 const pick=name=>testView?test[name]:{...curves[name],...curves[name].curve[budget]};
 const rows=[['Reviews','k'],['Fraud caught','tp'],['False alarms','fp'],['Fraud missed','fn'],['Legitimate outside queue','tn'],['Recall','recall'],['Precision','precision'],['Average precision','average_precision'],['Brier score','brier']];
 if(!testView)rows.push(['Brier before calibration','brier_before']);
 return rows.map(([title,key])=>[title,...['lightgbm','logistic'].map(name=>{
  let x=pick(name)[key];
  if(Array.isArray(x))x=x[0];
  return key==='average_precision'||key.startsWith('brier')?x.toFixed(6):display(x,key)
 })]);
}
function compareTable(){
 return '<div class="sectionTitle"><h2>Performance at '+(testView?1:budget/100)+'% capacity</h2></div><div class="scroller"><table><thead><tr><th>Metric</th><th>LightGBM</th><th>Logistic regression</th></tr></thead><tbody>'+comparisonRows().map(row=>'<tr>'+row.map(c=>'<td>'+c+'</td>').join('')+'</tr>').join('')+'</tbody></table></div>';
}
function resultBand(){
 return '<section class="card resultBand"><div><div class="eyeline">'+icon('lock')+' Locked test · 1% capacity</div><h2>23 more fraud cases caught with LightGBM</h2><p>Each model reviewed 968 of 96,843 applications. LightGBM still missed 1,157 of the 1,428 fraud cases.</p></div><div class="resultChart">'+Object.entries(names).map(([k,name])=>'<div class="line"><span>'+name+'</span><b>'+test[k].tp+'</b></div><div class="railBar"><div class="'+k+'" style="width:'+test[k].tp/300*100+'%"></div></div>').join('')+'</div></section>';
}
function comparison(){
 view.innerHTML='<div class="switch subnav"><button id="hold" aria-pressed="'+testView+'">Final test · Month 7</button><button id="valid" aria-pressed="'+(!testView)+'">Validation · Month 6</button></div>'+
 (testView?resultBand():'<div class="pair">'+chartBox()+controls()+'</div>')+
 '<section id="modelTable" class="card modelTable">'+compareTable()+'</section><div class="card notes"><h2>Reading the results</h2><p>Recall measures the share of all fraud cases caught. Precision measures how many reviews find fraud. Average precision summarizes ranking across thresholds. A lower Brier score means smaller squared probability errors.</p><p>We trained on months 0–3, selected settings on month 4 and refit through month 4. Month 5 calibrated scores. Validation on month 6 selected LightGBM. The final test used the same frozen models and review budget.</p></div>';
 $('hold').onclick=()=>{testView=true;paint()};
 $('valid').onclick=()=>{testView=false;paint()};
 bind();
}
function audit(){
 const model=test[kind], groups=model.groups, fp=auditMetric==='fpr', scale=fp?.05:.4;
 const values=groups.map(g=>g[auditMetric]?.[0]).filter(v=>v!=null);
 const range=Math.max(...values)-Math.min(...values);
 const label=fp?'False positive rate':'Recall';
 view.innerHTML='<div class="auditTabs">'+switcher('long')+'<span class="eyeline">'+icon('lock')+' 968 slots · 1% capacity</span></div>'+
 '<section class="card intervals"><div class="line"><h2>'+label+' by age</h2><div class="switch"><button id="fpr" aria-pressed="'+fp+'">False positives</button><button id="tpr" aria-pressed="'+(!fp)+'">Recall</button></div></div>'+
 '<p>'+(fp?'Among legitimate applications, how many entered the queue?':'Among fraud cases, how many entered the queue?')+' Lines show 95% Wilson intervals.</p>'+
 '<div class="auditHead"><span>Age band</span><div class="line"><span>0%</span><span>'+scale*100+'%</span></div><span>Rate and interval</span></div>'+
 groups.map(g=>{
  const v=g[auditMetric];
  return '<div class="auditRow"><b>'+g.band+'</b><div class="intervalTrack">'+(v?'<div class="whisker" style="left:'+v[1]/scale*100+'%;width:'+(v[2]-v[1])/scale*100+'%"></div><span style="left:'+v[0]/scale*100+'%"></span>':'')+'</div><div>'+(v?'<b>'+pct(v[0])+'</b> <small>'+pct(v[1])+' – '+pct(v[2])+'</small>':'<small>Too few cases</small>')+'</div></div>';
 }).join('')+'<p class="insight"><b>'+ (range*100).toFixed(2)+' percentage points</b> separate the lowest and highest reported rates. The 70+ group has only 410 legitimate applications and 31 fraud cases. Its false positive rate has a wide interval and its recall is suppressed.</p></section>'+
 '<section class="card modelTable"><div class="sectionTitle"><h2>Age-group counts</h2></div><div class="scroller"><table><thead><tr><th>Age band</th><th>Applications</th><th>Legitimate</th><th>Fraud</th><th>Reviewed</th><th>False alarms</th><th>Caught</th></tr></thead><tbody>'+groups.map(g=>'<tr><td>'+g.band+'</td>'+['n','negatives','positives','k','fp','tp'].map(k=>'<td>'+num(g[k])+'</td>').join('')+'</tr>').join('')+'</tbody></table></div></section>'+
 '<div class="card notes"><h2>What this audit can tell us</h2><p>Both models use one ranked queue across all age groups. Age, income and employment status are excluded from scoring, but other inputs can reflect group differences. Differences on this synthetic sample cannot establish their cause or show fairness in real banking.</p><p>Rates require at least 100 legitimate cases for false positives or 50 fraud cases for recall. Intervals describe individual estimates. They are not simultaneous tests of differences between groups.</p></div>';
 $('fpr').onclick=()=>{auditMetric='fpr';audit()};
 $('tpr').onclick=()=>{auditMetric='recall';audit()};
 bind();
}
async function cases(){
 $('download').disabled=!ready;
 if(!loadPromise)loadPromise=load();
 try{await loadPromise}catch(e){
  console.error(e);$('loading').textContent='Could not load the cases. Refresh in a recent browser to try again.';return;
 }
 if(screen!=='cases')return;
 $('download').disabled=false;
 const id=Number(location.hash.split('/')[1]);
 if(id && ids.indexOf(id)>=0){
  const i=ids.indexOf(id);
  $('filter').value=current().rank[i]<=stats().k?'review':'all';
  $('find').value='';selected=i;globalView=false;
 }
 update();
 if(id && mobile())$('detail').scrollIntoView({block:'start'});
}
function paint(){
 const inCases=screen==='cases', locked=screen==='audit'||(screen==='models'&&testView);
 $('period').innerHTML=icon('calendar')+(locked?'Month 7 · Test':'Month 6 · Validation');
 $('explorer').hidden=!inCases;
 view.hidden=inCases;
 $('download').disabled=false;
 $('heading').textContent=titles[screen][0];
 $('subtitle').textContent=titles[screen][1];
 document.title=titles[screen][0]+' · Review Queue';
 document.querySelectorAll('#pages a').forEach(a=>a.hash==='#'+screen?a.setAttribute('aria-current','page'):a.removeAttribute('aria-current'));
 if(screen==='overview')overview();
 if(screen==='audit')audit();
 if(screen==='models')comparison();
 if(inCases){view.innerHTML='';cases()}
}
function route(){
 const tab=location.hash.slice(1).split('/')[0];
 screen=Object.hasOwn(titles,tab)?tab:'overview';
 if(screen==='models')testView=true;
 window.scrollTo(0,0);
 paint();
}
function exportCSV(){
 let rows;
 if(screen==='audit'){
  rows=[['model','age_band','applications','reviews','legitimate','false_alarms','fraud','caught','fpr','fpr_low','fpr_high','recall','recall_low','recall_high'],...test[kind].groups.map(g=>[kind,g.band,g.n,g.k,g.negatives,g.fp,g.positives,g.tp,...(g.fpr||['','','']),...(g.recall||['','',''])])];
 }else if(screen==='cases'){
  if(!ready)return;
  const m=current();
  rows=[['case_id','rank','model','risk','budget_bps','outcome','field','log_odds_contribution'],...report.features.map((key,j)=>[ids[selected],m.rank[selected],kind,m.scores[selected],budget,outcome(selected)[0],key,m.terms[j*N+selected]])];
 }else if(screen==='models'){
  rows=[['month','capacity','metric','LightGBM','Logistic regression'],...comparisonRows().map(row=>[testView?7:6,testView?'1%':budget/100+'%',...row])];
 }else{
  rows=[['model','month','capacity','reviews','caught','missed','false_alarms','recall','precision'],...Object.keys(names).flatMap(k=>bands.map(b=>{
   const d=curves[k].curve[b];return [k,6,b/100+'%',d.k,d.tp,d.fn,d.fp,d.recall,d.precision]
  }))];
 }
 const csv=rows.map(r=>r.map(x=>'"'+String(x).replaceAll('"','""')+'"').join(',')).join('\r\n');
 const a=document.createElement('a');
 a.href=URL.createObjectURL(new Blob(['\ufeff'+csv],{type:'text/csv;charset=utf-8'}));
 a.download='review-queue-'+screen+'.csv';a.click();setTimeout(()=>URL.revokeObjectURL(a.href),1000);
}
$('download').onclick=exportCSV;
$('info').onclick=()=>$('help').showModal();
window.addEventListener('hashchange',route);
window.addEventListener('resize',draw);
route();
