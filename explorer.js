"use strict";
const $ = id => document.getElementById(id);
const fmt = new Intl.NumberFormat('en-US');
const num = n => fmt.format(n);
const pct = p => (100*p).toFixed(2)+'%';
const signed = x => (x<0?'−':'+')+Math.abs(x).toFixed(3);
const sigmoid = x => 1/(1+Math.exp(-x));
const names = {lightgbm:'LightGBM', logistic:'Logistic regression'};
const fields = {
 prev_address_months_count:'Previous address tenure',current_address_months_count:'Current address tenure',
 bank_months_count:'Bank account tenure',session_length_in_minutes:'Session length',
 device_distinct_emails_8w:'Emails on device · 8 weeks',intended_balcon_amount:'Intended transfer amount',
 name_email_similarity:'Name and email similarity',days_since_request:'Days since request',
 zip_count_4w:'Local applications · 4 weeks',velocity_6h:'Application rate · 6 hours',
 velocity_24h:'Application rate · 24 hours',velocity_4w:'Application rate · 4 weeks',
 bank_branch_count_8w:'Branch activity · 8 weeks',date_of_birth_distinct_emails_4w:'Emails per birth date · 4 weeks',
 email_is_free:'Free email provider',phone_home_valid:'Valid home phone',phone_mobile_valid:'Valid mobile phone',
 has_other_cards:'Other cards held',foreign_request:'Request from abroad',keep_alive_session:'Stay signed in',
 payment_type:'Payment type',housing_status:'Housing status',source:'Application channel',device_os:'Device OS'
};
const N=report.n, F=report.features.length, PAGE=9;
let ids, labels, values, levels, models;
let kind=report.preferred_at_1pct, selected, budget=report.budget_bps, page=0, filtered=[];
let expanded=false, globalView=false, ready=false;
const current=()=>models[kind];
const otherKind=()=>kind==='lightgbm'?'logistic':'lightgbm';
const stats=()=>report.models[kind].curve[budget];
const mobile=()=>matchMedia('(max-width:1130px)').matches;
const visibleId=i=>'#'+ids[i];

async function unpack(str,Type,size){
 const bytes=Uint8Array.fromBase64?Uint8Array.fromBase64(str):Uint8Array.from(atob(str),c=>c.charCodeAt(0));
 const stream=new Blob([bytes]).stream().pipeThrough(new DecompressionStream('gzip'));
 const data=new Type(await new Response(stream).arrayBuffer());
 if(data.length!==size)throw Error('Incorrect data size');
 return data;
}
async function load(){
 const inline=$('payload').textContent;
 const blocks=inline?[]:await Promise.all([0,1,2,3,4].map(async j=>{
  const res=await fetch('part'+j+'.bin');
  if(!res.ok)throw Error('Missing explanation data');
  return res.text();
 }));
 const raw=JSON.parse(inline||blocks.join(''));
 $('payload').remove();
 levels=raw.levels;
 [ids,labels,values]=await Promise.all([unpack(raw.ids,Uint32Array,N),unpack(raw.labels,Uint8Array,N),unpack(raw.values,Float32Array,N*F)]);
 models={};
 for(const [key,m] of Object.entries(raw.models)){
  const [order,scores,terms]=await Promise.all([unpack(m.order,Uint32Array,N),unpack(m.scores,Float64Array,N),unpack(m.terms,Float32Array,N*F)]);
  const rank=new Uint32Array(N);
  order.forEach((i,pos)=>rank[i]=pos+1);
  models[key]={order,rank,scores,terms,base:m.base,importance:m.importance};
 }
 selected=current().order[0];
 ready=true;
 update(true);
 $('loading').hidden=true;
 $('app').hidden=false;
}
function shownValue(j,i){
 const key=report.features[j], value=values[j*N+i];
 if(!Number.isFinite(value))return 'Missing';
 if(levels[key])return levels[key][value];
 if(key.endsWith('_months_count'))return value+' mo';
 if(key==='session_length_in_minutes')return value.toFixed(1)+' min';
 if(['phone_mobile_valid','phone_home_valid','email_is_free','foreign_request','has_other_cards','keep_alive_session'].includes(key))return value?'Yes':'No';
 return value.toLocaleString('en-US',{maximumFractionDigits:3});
}
function outcome(i){
 const inside=current().rank[i]<=stats().k;
 if(labels[i])return inside?['Caught fraud','good']:['Missed fraud','bad'];
 return inside?['False alarm','warn']:['Legitimate','neutral'];
}
function update(resetSelection=false){
 if(!ready)return;
 const d=stats(), m=current(), alt=models[otherKind()];
 $('capacity').value=budget;
 $('pct').textContent=(budget/100)+'%';
 $('capacity').setAttribute('aria-valuetext',$('pct').textContent+' of applications');
 for(const btn of document.querySelectorAll('[data-model]'))btn.setAttribute('aria-pressed',btn.dataset.model===kind);
 $('reviewed').textContent=num(d.k);
 $('caught').textContent=num(d.tp);
 $('missed').textContent=num(d.fn);
 $('false').textContent=num(d.fp);
 $('recall').textContent=pct(d.recall)+' recall';
 $('precision').textContent=pct(d.precision)+' precision';
 const filter=$('filter').value, q=$('find').value.trim().replace(/^#/,'');
 filtered=[];
 let selectedIndex=-1;
 for(const i of m.order){
  const inQueue=m.rank[i]<=d.k;
  if(q && !String(ids[i]).includes(q))continue;
  if(filter==='review' && !inQueue)continue;
  if(filter==='caught' && !(inQueue && labels[i]))continue;
  if(filter==='false' && !(inQueue && !labels[i]))continue;
  if(filter==='missed' && (inQueue || !labels[i]))continue;
  if(filter==='disagree' && inQueue===(alt.rank[i]<=d.k))continue;
  if(i===selected)selectedIndex=filtered.length;
  filtered.push(i);
 }
 if(resetSelection && filtered.length){selected=filtered[0];selectedIndex=0;}
 page=Math.floor(Math.max(0,selectedIndex)/PAGE);
 $('count').textContent=num(filtered.length);
 renderList(true);
 renderCase();
}
function renderList(focusSelected=false){
 const start=page*PAGE, end=Math.min(start+PAGE,filtered.length);
 const m=current();
 const items=filtered.slice(start,end).map(i=>{
  const [text,cls]=outcome(i);
  const row=document.createElement('button');
  row.className='record';
  row.dataset.case=ids[i];
  row.setAttribute('aria-pressed',selected===i);
  row.setAttribute('aria-label','Rank '+m.rank[i]+', case '+ids[i]+', risk '+pct(m.scores[i])+', '+text);
  row.innerHTML='<span>'+num(m.rank[i])+'</span><span>'+visibleId(i)+'</span><span>'+pct(m.scores[i])+'</span><span class="badge '+cls+'">'+text+'</span>';
  row.onclick=()=>{
   selected=i;
   $('rows').querySelectorAll('button').forEach(b=>b.setAttribute('aria-pressed',b===row));
   renderCase();
   if(mobile()){$('detail').focus({preventScroll:true});$('detail').scrollIntoView({block:'start'});}
  };
  return row;
 });
 $('rows').replaceChildren(...items);
 if(!items.length)$('rows').innerHTML='<p class="empty">No matching applications. Try another ID or reset the filters.</p>';
 $('rows').scrollTop=0;
 const selectedRow=$('rows').querySelector('[aria-pressed=true]');
 if(focusSelected && selectedRow && mobile())$('rows').scrollTop=selectedRow.offsetTop-items[0].offsetTop;
 $('page').textContent=items.length?num(start+1)+'–'+num(end)+' of '+num(filtered.length):'0 results';
 $('prev').disabled=page===0;
 $('next').disabled=end>=filtered.length;
}
function renderCase(){
 const m=current(), i=selected, d=stats(), alt=models[otherKind()];
 const inQueue=m.rank[i]<=d.k, isFraud=Boolean(labels[i]);
 const [text,cls]=outcome(i);
 $('case').textContent='Case '+visibleId(i);
 $('outcome').textContent=text;
 $('outcome').className='badge '+cls;
 $('position').textContent='Rank '+num(m.rank[i])+' · '+(inQueue?'In queue':'Outside queue');
 $('risk').textContent=pct(m.scores[i]);
 $('threshold').textContent=pct(m.scores[m.order[d.k-1]]);
 $('otherName').textContent=names[otherKind()];
 $('other').textContent=pct(alt.scores[i])+' · Rank '+num(alt.rank[i]);
 $('other').setAttribute('aria-label','Inspect with '+names[otherKind()]+', '+$('other').textContent);
 const rank=m.rank[i], gap=rank-d.k;
 let decision;
 if(gap===0)decision='This case takes the last review slot.';
 else if(inQueue)decision='This case ranks inside the top '+num(d.k)+'.';
 else decision='This case falls '+num(gap)+' place'+(gap===1?'':'s')+' below the review cutoff.';
 $('verdict').textContent=decision+' The recorded outcome was '+(isFraud?'fraud.':'legitimate.')+
  (!filtered.includes(i)?' This selection is outside the current filter.':'');
 renderBars();
}
function renderBars(){
 const m=current(), i=selected;
 const terms=report.features.map((key,j)=>({key,j,value:globalView?m.importance[j]:m.terms[j*N+i]}));
 terms.sort((a,b)=>Math.abs(b.value)-Math.abs(a.value));
 const pos=terms.filter(t=>t.value>0), neg=terms.filter(t=>t.value<0);
 const describe=t=>fields[t.key]+' ('+shownValue(t.j,i)+')';
 $('takeaway').textContent=globalView?
  fields[terms[0].key]+' had the largest average impact on this model’s scores. These bars measure the size of each effect, regardless of direction.':
  [pos.length?describe(pos[0])+' raised this score the most.':'',
   neg.length?describe(neg[0])+' lowered it the most.':''].join(' ');
 let visible=terms;
 if(!expanded){
  if(globalView)visible=terms.slice(0,6);
  else{
   visible=pos.slice(0,Math.max(4,6-neg.length));
   visible=visible.concat(neg.slice(0,6-visible.length));
  }
 }
 $('chartTitle').textContent=globalView?'What matters across month 6?':'What moved this score?';
 $('local').setAttribute('aria-pressed',!globalView);
 $('global').setAttribute('aria-pressed',globalView);
 $('method').textContent=globalView?'Mean absolute impact · 108,168 cases · log-odds':
  (kind==='lightgbm'?'TreeSHAP':'Linear contributions')+' · log-odds';
 $('key').style.display=globalView?'none':'flex';
 const max=Math.abs(terms[0].value)||1;
 const rows=visible.map(t=>{
  const line=document.createElement('div'), negative=t.value<0;
  line.className='driver';
  const val=globalView?'':shownValue(t.j,i);
  const sign=globalView?'':negative?'negative':'positive';
  const fill=globalView?'mean':negative?'down':'up';
  const number=globalView?t.value.toFixed(3):signed(t.value);
  line.innerHTML='<span class="name"></span><span class="value"></span><div class="track" aria-hidden="true"><div class="fill '+fill+'" style="width:'+100*Math.abs(t.value)/max+'%"></div></div><span class="amount '+sign+'">'+number+'</span>';
  line.querySelector('.name').textContent=fields[t.key];
  line.querySelector('.value').textContent=val;
  line.title=t.key;
  return line;
 });
 $('bars').replaceChildren(...rows);
 $('more').textContent=expanded?'Show key features':'Show all '+F+' features';
 $('more').setAttribute('aria-expanded',expanded);
 $('math').hidden=globalView;
 if(!globalView){
  const sum=terms.reduce((s,t)=>s+t.value,0), logit=m.base+sum;
  if(Math.abs(sigmoid(logit)-m.scores[i])>1e-6)throw Error('Score and explanation do not match');
  $('formula').textContent='Baseline '+m.base.toFixed(4)+' + combined impact ('+sum.toFixed(4)+') = '+logit.toFixed(4)+' log-odds → '+pct(sigmoid(logit))+' risk.';
  $('formulaNote').textContent='The starting score corresponds to '+pct(sigmoid(m.base))+'. All '+F+' contributions are added in log-odds before converting to a percentage. '+
   (expanded?'Values shown are rounded.':'The '+(F-visible.length)+' other features together contribute '+signed(sum-visible.reduce((s,t)=>s+t.value,0))+'.');
 }
}
function modelChange(name){
 if(!ready)return;
 kind=name;update();
}
function locate(i){
 selected=i;
 $('find').value='';
 $('filter').value='all';
 update();
}
$('models').querySelectorAll('button').forEach(btn=>btn.onclick=()=>modelChange(btn.dataset.model));
$('capacity').oninput=()=>{budget=Number($('capacity').value);update();};
$('filter').onchange=()=>{$('find').value='';update(true);};
$('find').oninput=()=>{$('filter').value='all';update(true);};
$('cutoff').onclick=()=>locate(current().order[stats().k-1]);
$('locate').onclick=()=>locate(selected);
$('prev').onclick=()=>{page--;renderList();};
$('next').onclick=()=>{page++;renderList();};
$('other').onclick=()=>modelChange(otherKind());
$('back').onclick=()=>document.querySelector('.list').scrollIntoView({block:'start'});
$('more').onclick=()=>{expanded=!expanded;renderBars();};
$('local').onclick=()=>{globalView=false;renderBars();};
$('global').onclick=()=>{globalView=true;renderBars();};
$('reset').onclick=()=>{
 expanded=false;globalView=false;kind=report.preferred_at_1pct;budget=report.budget_bps;
 $('filter').value='review';$('find').value='';$('math').open=false;update(true);
};
$('guide').onclick=$('mathBtn').onclick=()=>$('help').showModal();
