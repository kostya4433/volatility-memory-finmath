/**
 * Editable reserve slides for the frozen v0.5 study, presentation v0.6.
 * Original assembly assisted by OpenAI tools. Numbers are read from evidence.json;
 * no market simulations, hypothesis tests, sessions, or exports occur here.
 */
import {body,text,box,line,nativeTable,chartAxes,C,FONT} from './deck.mjs';

const NONE={style:'solid',fill:'none',width:0};
const finite=(v,label)=>{if(!Number.isFinite(v))throw new Error(`Missing finite evidence: ${label}`);return v;};
const fmt=(v,digits=4,signed=false)=>{
 finite(v,'display value');
 const rounded=Math.abs(v).toFixed(digits).replace('.',',');
 return (v<0?'−':signed&&v>0?'+':'')+rounded;
};
const interval=(values,digits=4)=>{
 if(!Array.isArray(values)||values.length!==2||!values.every(Number.isFinite)||values[0]>values[1])throw new Error('Invalid confidence interval');
 return `[${fmt(values[0],digits)}; ${fmt(values[1],digits)}]`;
};
const requireRow=(rows,id,key='id')=>{
 const row=rows?.find(r=>r[key]===id);if(!row)throw new Error(`Missing evidence row: ${id}`);return row;
};
function pp(row){
 if(row.display_scale_from_raw!==100||!String(row.units).startsWith('п.п.'))throw new Error('Expected evidence already in percentage points');
 finite(row.estimate,'percentage-point effect');
 if(Math.abs(row.estimate-100*finite(row.estimate_raw,'raw effect'))>1e-10)throw new Error('Inconsistent percentage-point conversion');
 return row.estimate;
}
function tableStyle(table,rows,columns,{inset=8,align='left',size=17}={}){
 for(let r=0;r<rows;r++)for(let c=0;c<columns;c++){
  const cell=table.getCell(r,c);
  cell.text.style={typeface:FONT,fontSize:`${size}pt`,color:r===0?C.white:C.ink,bold:r===0,
   insets:inset,verticalAlignment:'middle',alignment:align};
 }
 return table;
}
function header(p,n,content,subtitle,source,assets){
 const d=content?.slides?.[n-1];
 if(!d||d.kind!=='backup')throw new Error(`Missing approved backup content for slide ${n}`);
 return body(p,n,d.title,'Резерв · '+subtitle,source,assets);
}

function exposureSlide(p,n,e,content,assets){
 const rows=e.exposure_effects?.rows;
 if(!Array.isArray(rows)||rows.length!==5||e.exposure_effects.family_size!==5)throw new Error('Five exposure effects are required');
 const h3=requireRow(e.primary_tests?.rows,'H3');
 const s=header(p,n,content,'Пять уровней объёма опционов; по 500 независимых пар окон на каждый',
  'v0.4. На графике совместные 95% интервалы для пяти уровней. Интервал наклона — отдельный bootstrap-t',assets);
 text(s,'Exposure plot quantity','Разница «10 − 120 дней», п.п.',56,242,740,36,19,C.navy,true);
 const series=[];
 for(const r of rows){
  pp(r);interval(r.ci95_simultaneous);
  if(r.n_pairs!==500)throw new Error('Exposure pair count differs from the frozen design');
  const x=r.exposure,[low,high]=r.ci95_simultaneous;
  series.push({name:`95% интервал, e=${x}`,xValues:[x,x],values:[low,high],line:{style:'solid',fill:C.purple,width:2.5},marker:{symbol:'none'}});
  for(const [suffix,y] of [['low',low],['high',high]])series.push({name:`e=${x} ${suffix}`,xValues:[x-.018,x+.018],values:[y,y],line:{style:'solid',fill:C.purple,width:2.5},marker:{symbol:'none'}});
 }
 series.push({name:'Ноль',xValues:[.4,1.6],values:[0,0],line:{style:'dashed',fill:C.muted,width:1.5},marker:{symbol:'none'}});
 series.push({name:'Средняя разница окон',xValues:rows.map(r=>r.exposure),values:rows.map(r=>r.estimate),line:NONE,marker:{symbol:'circle',size:9,fill:C.navy,line:NONE}});
 s.charts.add('scatter',{position:{left:56,top:282,width:760,height:310},series,
  scatterOptions:{style:'lineWithMarkers'},hasLegend:false,chartFill:C.white,chartLine:NONE,plotAreaFill:C.white,plotAreaLine:NONE,
  xAxis:{...chartAxes(),min:.25,max:1.75,majorUnit:.25,numberFormatCode:'0.00',position:'bottom',majorGridlines:null},
  yAxis:{...chartAxes(),min:-.1,max:.5,majorUnit:.1,numberFormatCode:'0.00',position:'left'}});
 text(s,'Exposure axis','e — множитель количества опционов',130,605,685,33,16,C.muted);
 box(s,'H3 effect panel',862,245,362,193,C.navy,'none',12);
 text(s,'H3 slope label','Средний наклон',883,265,321,42,18,C.white,true);
 text(s,'H3 slope',fmt(pp(h3),3,true),883,309,321,62,34,C.lime,true);
 text(s,'H3 slope interval',`п.п. на +1 к e\n95% ${interval(h3.ci95_bootstrap_t,3)}`,883,377,321,53,16,C.white);
 text(s,'H3 scope','Положительный тренд\nне доказывает строгую\nмонотонность или порог',862,474,362,98,19,C.ink);
 text(s,'H3 inference caveat','HC3, Holm: 3 гипотезы.\nВывод приближённый',862,598,362,50,16,C.muted);
 return s;
}

function factorialSlide(p,n,e,content,assets){
 const rows=e.mechanism?.descriptive_window_effects;
 const get=id=>{const r=requireRow(rows,id);pp(r);if(r.interval_scope!=='pointwise_descriptive')throw new Error('D intervals must remain pointwise');return r;};
 const cell=id=>{const r=get(id);return `${id}  ${fmt(r.estimate,4,true)}\n${interval(r.ci95,4)}`;};
 const s=header(p,n,content,'D = волатильность окна 10 − окна 120; эффекты и интервалы (п.п.)',
  'v0.5. Четыре D: отдельные описательные 95% интервалы. Три C: другое, совместное семейство',assets);
 const values=[['Источник σ / ρ','ρ: своя история','ρ: контрольная'],
  ['σ: своя',cell('D11'),cell('D10')],['σ: контрольная',cell('D01'),cell('D00')]];
 const t=nativeTable(s,values,{x:56,y:245,w:744,h:300,widths:[160,292,292],fontsize:16});
 tableStyle(t,3,3,{inset:10,align:'center',size:16});
 for(let r=1;r<3;r++)t.getCell(r,0).text.style={typeface:FONT,fontSize:'16pt',color:C.ink,bold:true,insets:10,verticalAlignment:'middle',alignment:'center'};
 text(s,'C definitions title','Разности этих эффектов',840,250,384,42,20,C.navy,true);
 text(s,'C sigma formula','Cσ = D11 − D01',840,312,384,45,21,C.ink);
 text(s,'C rho formula','Cρ = D11 − D10',840,375,384,45,21,C.navy,true);
 text(s,'Interaction formula','I = D11 − D10\n     − D01 + D00',840,438,384,74,20,C.ink);
 text(s,'Indices definition','Первый индекс: σ. Второй: ρ.\n1 — своя; 0 — контрольная история',56,572,744,64,18,C.ink);
 text(s,'D00 limitation','D00 не «чистая gamma»:\nσ, spot и контракты меняются',840,572,384,64,18,C.muted);
 return s;
}

function ensemblesSlide(p,n,e,content,assets){
 const h1=requireRow(e.primary_tests?.rows,'H1');
 const d11=requireRow(e.mechanism?.descriptive_window_effects,'D11');
 const base=requireRow(e.calibration?.candidate_effects,e.calibration.baseline_candidate_id,'candidate_id');
 pp(h1);pp(d11);pp(base.volatility_difference);
 const s=header(p,n,content,'Разные независимые наборы seeds и размеры выборок; центральная H1 не заменена',
  'Источники: v0.4; механизм v0.5; калибровочный ансамбль v0.5. Все значения уже приведены к п.п.',assets);
 const values=[['Оценка','Пар','Эффект, п.п.','Отдельный 95% ДИ','Назначение'],
  ['H1 · v0.4',String(h1.n_independent_pairs),fmt(h1.estimate,5,true),interval(h1.ci95_bootstrap_t,5),'Основная репликация\nbootstrap-t'],
  ['D11 · механизм',String(e.mechanism.n_seed_blocks),fmt(d11.estimate,5,true),interval(d11.ci95,5),'Контрасты механизма\nописательный bootstrap-t'],
  [`Кандидат ${base.candidate_id}`,String(base.n_pairs),fmt(base.volatility_difference.estimate,5,true),interval(base.volatility_difference.ci95,5),'Аудит калибровок\nописательный t-интервал']];
 const t=nativeTable(s,values,{x:56,y:245,w:1168,h:278,widths:[220,75,180,302,391],fontsize:16});
 tableStyle(t,4,5,{inset:8,align:'left',size:16});
 for(let r=1;r<4;r++)for(let c=1;c<4;c++)t.getCell(r,c).text.style={typeface:FONT,fontSize:'16pt',color:C.ink,bold:false,insets:8,verticalAlignment:'middle',alignment:'center'};
 box(s,'Separate ensembles statement',56,555,1168,88,C.pale,'none',10);
 text(s,'Separate ensembles meaning','Различия точек отражают ошибку Монте-Карло. Выборки не объединяли.\nИнтервалы не составляют общую семью; удобную оценку не выбирали',78,573,1124,62,19,C.ink);
 return s;
}

function calibrationSlide(p,n,e,content,assets){
 const candidates=e.calibration?.candidate_effects;
 if(!Array.isArray(candidates)||candidates.length!==10)throw new Error('All ten calibration candidates must be retained');
 const s=header(p,n,content,'Все 10 заранее выбранных кандидатов; отдельные описательные интервалы эффекта (п.п.)',
  'Фильтр задан после v0.4, до новых расчётов. Это конечная чувствительность, не область доверия для параметров',assets);
 const values=[['ID','Эффект','Отдельный 95% ДИ','Train / valid.'],...candidates.map(r=>{
  pp(r.volatility_difference);
  return [String(r.candidate_id)+(r.is_baseline?'*':''),fmt(r.volatility_difference.estimate,5,true),interval(r.volatility_difference.ci95,4),`${r.train_gate_passed?'да':'нет'} / ${r.validation_gate_passed?'да':'нет'}`];
 })];
 const t=nativeTable(s,values,{x:56,y:245,w:690,h:352,widths:[75,136,279,200],fontsize:15});
 // Cell margins belong to tcPr. Keep bodyPr insets zero to avoid adding
 // text-box padding to native table-cell padding in the PPTX export.
 t.cells.block({row:0,column:0,rowCount:11,columnCount:4}).assign({margins:{top:4,right:4,bottom:4,left:4}});
 tableStyle(t,11,4,{inset:0,align:'center',size:15});
 text(s,'Baseline key',`* ${e.calibration.baseline_candidate_id} — базовая калибровка. Все интервалы индивидуальные`,56,625,690,29,15,C.muted);
 box(s,'Calibration gate rule',785,245,439,229,C.pale,'none',10);
 text(s,'Gate heading','Правило допуска',805,264,399,38,21,C.navy,true);
 text(s,'Moment criterion','|среднее − цель| + t × MCSE\n≤ 2 × исходный scale',805,319,399,65,18,C.ink);
 text(s,'ACF criterion','|ACF(r)| + t × MCSE ≤ 0,10\nи ни одного сбоя',805,397,399,66,18,C.ink);
 text(s,'Calibration sample','40 train + 40 validation\n+ 40 пар окон; только e = 1',785,503,439,66,19,C.ink);
 text(s,'Calibration scope','Цели прежние, seeds новые.\nH3 здесь не переоценивается',785,592,439,62,17,C.muted);
 return s;
}

function controlsSlide(p,n,e,content,assets){
 const blocks=e.mechanism?.n_seed_blocks;
 if(blocks!==200)throw new Error('Unexpected mechanism control block count');
 const s=header(p,n,content,`${blocks} блоков контролей: межоконная разница полных путей цен точно равна нулю`,
  'v0.5: контроли и независимый пересчёт сохранённых результатов. Эти проверки не создают новую рыночную выборку',assets);
 const values=[['Контроль','Проверяемое следствие'],
  ['Ценовой вклад хеджа выключен','Цены двух окон совпадают.\nОборот дилеров может различаться'],
  ['Одинаковая постоянная σ','Совпадают цены\nи суммарный запас хеджа']];
 const t=nativeTable(s,values,{x:56,y:245,w:1168,h:246,widths:[563,605],fontsize:19});
 tableStyle(t,3,2,{inset:12,align:'left',size:19});
 text(s,'Accounting identity','r = вклад фона + вклад хеджа',56,520,574,40,22,C.navy,true);
 text(s,'Conservation','Деньги и акции сохраняются\nс учётом внешнего резерва',56,574,574,66,18,C.ink);
 text(s,'Independent recalculation','Метрики и статистика пересчитаны\nпо траекториям и таблицам',685,520,539,66,18,C.ink);
 text(s,'Reference scope','Базовый скалярный эталон не реализует\nвсе новые donor-вмешательства',685,598,539,53,16,C.muted);
 return s;
}

function sourcesSlide(p,n,e,content,assets){
 const s=header(p,n,content,'Известные правила объединены в собственный контролируемый агентный эксперимент',
  'DOI и полные ссылки — в заметках. Источники не доказывают знак 10/120. Использование ИИ от OpenAI раскрыто',assets);
 box(s,'Black Scholes block',56,245,564,192,C.navy,'none',12);
 text(s,'Delta heading','Дельта call и запас хеджа',78,263,520,37,21,C.white,true);
 text(s,'Delta formula','Δ = Φ(d₁);     запас = qΔ',78,314,520,40,22,C.white);
 text(s,'d1 formula','d₁ = [ln(S/K) + (r + σ²/2)τ] / (σ√τ)',78,371,520,43,18,C.white);
 box(s,'Rolling sigma block',652,245,572,192,C.pale,'none',12);
 text(s,'Sigma heading','Оценка входной волатильности',674,263,528,37,21,C.navy,true);
 text(s,'Sigma formula','σ̂(w) = √252 × sd(r)',674,314,528,41,23,C.navy);
 text(s,'Sigma observations','r — последние w завершённых доходностей.\nБудущие изменения цены не используются',674,370,528,56,17,C.ink);
 const values=[['Источник','Роль в модели'],['Black–Scholes (1973)','Дельта call для хеджирования'],
  ['Foster–Nelson (1996)','Свойства скользящей оценки'],['Schmitt–Westerhoff (2017)','Координация шумовых заявок']];
 const t=nativeTable(s,values,{x:56,y:465,w:1168,h:180,widths:[500,668],fontsize:17});
 tableStyle(t,4,2,{inset:8,align:'left',size:17});
 return s;
}

/** Adds one reserve slide to the caller's existing ArtifactSession presentation. */
export function buildBackup(p,n,e,content,assets){
 if(!e?.presentation_only||e.new_market_simulations!==0||e.new_hypothesis_tests!==0)throw new Error('Expected frozen presentation-only evidence');
 const builders={14:exposureSlide,15:factorialSlide,16:ensemblesSlide,17:calibrationSlide,18:controlsSlide,19:sourcesSlide};
 if(!builders[n])throw new RangeError(`Backup slide ${n} is outside 14..19`);
 return builders[n](p,n,e,content,assets);
}
