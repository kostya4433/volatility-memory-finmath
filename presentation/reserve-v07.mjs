/** Reserve slides 14–22 for the fixed v0.7 follow-up.
 * Native charts/tables use complete saved evidence. Only mathematical
 * expressions are embedded as rendered LaTeX assets with retained sources.
 * Original AI-assisted assembly, OpenAI tools. No simulations or inference.
 */
import fs from 'node:fs';
import path from 'node:path';
import {body,text,box,line,nativeTable,forest,C,FONT} from './deck.mjs';
import {buildBackup} from './backup.mjs';

const TITLES={14:'Экспозиция и эффект короткого окна',15:'Четыре разности и пять контрастов',
 16:'Все пять условных эффектов',17:'Время хеджа меняет результат',
 18:'Проверяем горизонты 1, 5 и 21 день',19:'Формулы дельты и оценки волатильности',
 20:'Проверки расчёта на сохранённых траекториях',21:'Все десять калибровок',
 22:'Литература и границы исследования'};
const finite=(x,name)=>{if(!Number.isFinite(x))throw new Error(`Missing finite evidence: ${name}`);return x;};
const fmt=(x,n=3,sign=false)=>{finite(x,'number');return (x<0?'−':sign&&x>0?'+':'')+Math.abs(x).toFixed(n).replace('.',',');};
const ci=(a,n=3)=>{if(!Array.isArray(a)||a.length!==2||a.some(x=>!Number.isFinite(x))||a[0]>a[1])throw new Error('Invalid interval');return `[${fmt(a[0],n)}; ${fmt(a[1],n)}]`;};
const get=(rows,id,key='id')=>{const r=rows?.find(x=>x[key]===id);if(!r)throw new Error(`Missing ${id}`);return r;};

function header(p,n,content,subtitle,source,assets){
 const title=content?.slides?.[n-1]?.title||TITLES[n];
 return body(p,n,title,subtitle,source,assets);
}
function formula(s,id,mathDir,x,y,w,h){
 const manifest=JSON.parse(fs.readFileSync(path.join(mathDir,'sources.json'),'utf8'));
 if(!manifest[id]?.latex)throw new Error(`Missing formula source: ${id}`);
 const source=path.join(mathDir,id+'.png');
 s.images.add({name:'Formula '+id,blob:fs.readFileSync(source),contentType:'image/png',
  alt:manifest[id].latex,position:{left:x,top:y,width:w,height:h},fit:'contain'});
}
function table(s,values,options={}){
 const {fontsize=17,...rest}=options;
 const t=nativeTable(s,values,{fontsize,...rest});
 t.cells.block({row:0,column:0,rowCount:values.length,columnCount:values[0].length})
  .assign({margins:{top:5,right:8,bottom:5,left:8}});
 for(let r=0;r<values.length;r++)for(let c=0;c<values[0].length;c++){
  t.getCell(r,c).text.style={typeface:FONT,fontSize:`${fontsize}pt`,color:r?C.ink:C.white,
   bold:r===0,insets:0,verticalAlignment:'middle',alignment:c===0?'left':'center'};
 }
 return t;
}
function validateStudy(a,n,names){
 if(a?.n_seed_blocks!==n||a.failed_runs!==0||JSON.stringify(a.family)!==JSON.stringify(names))
  throw new Error('Incomplete or unexpected fixed study');
 if(a.bootstrap_repetitions!==50000||a.quantile_method!=='higher')throw new Error('Changed interval family');
 if(a.path_audit?.performed!==true||a.path_audit.paths_checked!==a.planned_runs)
  throw new Error('Every planned trajectory must be audited');
 for(const name of names){const r=a.estimates[name];finite(r.estimate_percentage_points,name);ci(r.interval_percentage_points);}
 return a;
}
function estimateRows(a,names){
 return names.map((name,i)=>{const r=a.estimates[name];return {name,value:r.estimate_percentage_points,
  low:r.interval_percentage_points[0],high:r.interval_percentage_points[1],
  color:name.startsWith('R')?C.navy:name==='I'||name==='T_interaction'?C.muted:C.purple};});
}

function exposure(p,n,e,content,assets){
 // Preserve the published v0.4 exhibit, including its original family of five.
 const mapped={...content,slides:[...(content?.slides||[])]};
 mapped.slides[13]={...(mapped.slides[13]||{}),title:content?.slides?.[13]?.title||TITLES[14],kind:'backup'};
 return buildBackup(p,14,e.legacy,mapped,assets);
}

function factorial(p,n,e,content,assets,mathDir){
 const a=validateStudy(e.precision,800,['S0','S1','R0','R1','I']);
 const s=header(p,n,content,'У каждого канала есть своя или общая внешняя история',
  '800 независимых сценариев. D в п.п. годовой волатильности, отдельные 95% t-интервалы. Пять контрастов образуют общую семью',assets);
 formula(s,'window_difference',mathDir,56,238,640,52);
 const names={D00:'D₀₀',D01:'D₀₁',D10:'D₁₀',D11:'D₁₁'};
 const cell=id=>{const r=a.descriptive_D[id];if(r.interval_scope!=='individual_descriptive_t_not_joint')throw new Error('Wrong D interval scope');
  return `${names[id]}  ${fmt(r.estimate_percentage_points,4,true)}\n${ci(r.interval_percentage_points,4)}`;};
 table(s,[['Источник σ / ρ','ρ внешняя','ρ своя'],['σ внешняя',cell('D00'),cell('D01')],
  ['σ своя',cell('D10'),cell('D11')]],{x:56,y:307,w:680,h:225,widths:[170,255,255],fontsize:16});
 text(s,'Index definition','Первый индекс относится к σ, второй к ρ.\n0 означает внешнюю историю, 1 собственную',56,555,680,68,17,C.ink);
 text(s,'Panel heading','Разности эффекта окна',792,242,432,36,21,C.navy,true);
 for(const [i,id] of ['S0','S1','R0','R1','interaction'].entries())
  formula(s,id,mathDir,790,297+i*59,434,47);
 text(s,'Interaction scope','Взаимодействие связано с остальными\nконтрастами. Ранг системы равен трём',792,599,432,55,16,C.muted);
 return s;
}

function allContrasts(p,n,e,content,assets){
 const a=validateStudy(e.precision,800,['S0','S1','R0','R1','I']);
 const s=header(p,n,content,'Одна общая поправка для пяти контрастов, 50 000 перевыборок целых сценариев',
  'Интервалы условны относительно фиксированной модели. Нулевой эффект и экономическая эквивалентность не установлены',assets);
 const rows=estimateRows(a,a.family);
 forest(s,rows,{left:360,top:243,width:560,height:350,min:-.05,max:.25,step:.05});
 const labels=['S₀  своя σ, внешняя ρ','S₁  своя σ, своя ρ','R₀  своя ρ, внешняя σ',
  'R₁  своя ρ, своя σ','I  взаимодействие'];
 rows.forEach((r,i)=>{const y=258+i*66;text(s,'Contrast '+i,labels[i],56,y,294,43,17,C.navy,i===3);
  text(s,'Interval '+i,`${fmt(r.value,4,true)}\n${ci([r.low,r.high],4)}`,950,y-4,274,58,16,C.ink);});
 text(s,'Axis label','Изменение разницы 10 − 120 дней, п.п. годовой волатильности',360,603,864,34,15,C.muted);
 text(s,'Monte Carlo precision',`Максимальная полуширина ${fmt(Math.max(...a.family.map(k=>a.estimates[k].halfwidth_percentage_points)),4)} п.п. при плане 0,05 п.п.`,56,638,1168,28,15,C.muted);
 return s;
}

function timing(p,n,e,content,assets,mathDir){
 const a=validateStudy(e.timing,400,['T_own','T_donor','T_interaction']);
 const s=header(p,n,content,'Сравниваем хедж по цене начала дня с хеджем после фоновых сделок',
  '400 независимых сценариев. Отдельная семья трёх одновременных 95% интервалов. Оценка σ всегда собственная',assets);
 formula(s,'timing',mathDir,56,235,538,58);
 const rows=estimateRows(a,a.family);
 forest(s,rows,{left:370,top:321,width:584,height:255,min:-.25,max:.05,step:.05});
 const labels=['Своя ρ','Внешняя ρ','Разница этих изменений'];
 rows.forEach((r,i)=>{const y=346+i*75;text(s,'Timing contrast '+i,labels[i],56,y,290,59,18,C.navy);
  text(s,'Timing interval '+i,`${fmt(r.value,4,true)}\n${ci([r.low,r.high],4)}`,976,y,248,58,16,C.ink);});
 text(s,'Timing units','Изменение эффекта короткого окна, п.п. годовой волатильности',370,592,854,34,15,C.muted);
 text(s,'Timing interpretation','Меняется доступная дилеру цена. Торговые правила и исполнение остаются прежними',56,635,1168,29,17,C.navy,true);
 return s;
}

function horizons(p,n,e,content,assets,mathDir){
 const h=e.horizons;
 if(h?.status!=='complete'||h.configuration?.n_seed_pairs!==500||h.estimates?.length!==3)
  throw new Error('Incomplete horizon evidence');
 const s=header(p,n,content,'Те же 500 старых пар. Доходности складываем в неперекрывающиеся периоды',
  'Описательная семья трёх 95% интервалов, 20 000 перевыборок. Дневная H1 сохранена. Новых симуляций здесь нет',assets);
 const rows=h.estimates.map(r=>({name:`${r.horizon} дн.`,value:finite(r.mean_difference_pp,'horizon effect'),
  low:r.lower_joint95_pp,high:r.upper_joint95_pp,color:C.navy}));
 forest(s,rows,{left:248,top:250,width:640,height:285,min:0,max:.30,step:.05});
 h.estimates.forEach((r,i)=>{text(s,'Horizon '+i,`${r.horizon} ${r.horizon%10===1?'день':'дней'}`,56,279+i*84,180,44,21,C.navy,true);
  text(s,'Horizon values '+i,`${fmt(r.mean_difference_pp,3,true)} п.п.\n${ci([r.lower_joint95_pp,r.upper_joint95_pp],3)}`,934,277+i*84,290,62,18,C.ink);});
 text(s,'Horizon plot units','Разница окон 10 − 120 дней, п.п. годовой волатильности',248,548,976,32,15,C.muted);
 formula(s,'horizon',mathDir,56,587,545,72);
 text(s,'Horizon counts','На путь: 2 000, 400 и 95 сумм.\nПри 21 дне последние 5 доходностей отброшены',644,595,580,59,17,C.ink);
 return s;
}

function formulas(p,n,e,content,assets,mathDir){
 const s=header(p,n,content,'Дилер применяет формулу Black–Scholes к прошлой оценке риска',
  'Black–Scholes (1973), Foster–Nelson (1996). Здесь формула задаёт торговое правило внутри агентного рынка',assets);
 box(s,'Delta surface',56,244,568,233,C.navy,'none',10);
 text(s,'Panel heading','Дельта call и запас акций',78,265,524,38,21,C.white,true);
 formula(s,'delta',mathDir,78,311,524,55);
 formula(s,'d1',mathDir,78,376,524,87);
 text(s,'Delta explanation','Δ показывает чувствительность call к цене акции.\nq задаёт количество проданных опционов',56,508,568,74,17,C.ink);
 box(s,'Sigma surface',656,244,568,233,C.pale,'none',10);
 text(s,'Panel heading','Входная волатильность',678,265,524,38,21,C.navy,true);
 formula(s,'rolling',mathDir,678,320,524,65);
 formula(s,'return',mathDir,678,410,524,43);
 text(s,'Past information','t — последнее закрытие перед новым шагом.\nБерём w завершённых доходностей',656,508,568,74,18,C.ink);
 text(s,'Model assumption','Формула хеджа не гарантирует нормальность логарифмических доходностей',56,614,1168,43,18,C.navy,true);
 return s;
}

function controls(p,n,e,content,assets,mathDir){
 const p1=validateStudy(e.precision,800,['S0','S1','R0','R1','I']);
 const t=validateStudy(e.timing,400,['T_own','T_donor','T_interaction']);
 const audited=p1.path_audit.paths_checked+t.path_audit.paths_checked;
 const s=header(p,n,content,`${audited.toLocaleString('ru-RU')} траекторий: повторяем метрики и проверяем учёт денег и акций`,
  '800 основных и 400 вторичных сценариев. Сценарий объединяет зависимые ветви. Проверки реализации не подтверждают адекватность рынка',assets);
 table(s,[['Проверка','Что должно совпасть'],
  ['Влияние хеджа на цену выключено','Цены окон 10 и 120 дней'],
  ['Одинаковая постоянная σ','Цены и суммарный запас хеджа'],
  ['Деньги и акции','Суммы агентов вместе с внешним резервом'],
  ['Повторный расчёт','Метрики траекторий и сохранённые таблицы']],
  {x:56,y:245,w:1168,h:273,widths:[530,638],fontsize:18});
 formula(s,'decomposition',mathDir,56,545,650,55);
 text(s,'Path audit status',`Все ${audited.toLocaleString('ru-RU')} путей\nпрошли повторный пересчёт`,772,546,452,65,21,C.navy,true);
 const independent=e.independent_audit;
 const passed=independent?.status==='passed'||independent?.passed===true;
 text(s,'Independent audit status',passed?'Отдельный аудит подтвердил числовые результаты обоих опытов':
  'Статус отдельного аудита публикуется вместе с полным протоколом проверки',56,626,1168,34,17,C.muted);
 return s;
}

function calibrations(p,n,e,content,assets,mathDir){
 const a=e.legacy.calibration;const rows=a?.candidate_effects;
 if(!Array.isArray(rows)||rows.length!==10)throw new Error('All ten original candidates required');
 const s=header(p,n,content,'Все заранее выбранные кандидаты. У каждой оценки отдельный описательный 95% интервал',
  'Калибровочный ансамбль v0.5. По 40 train, 40 validation и 40 пар окон. Это конечная проверка чувствительности',assets);
 const values=[['ID','Эффект, п.п.','Отдельный 95% ДИ','Train / valid.'],...rows.map(r=>{
  const d=r.volatility_difference;
  if(d.display_scale_from_raw!==100||Math.abs(d.estimate-100*d.estimate_raw)>1e-10)
   throw new Error('Calibration effect unit mismatch');
  return [String(r.candidate_id)+(r.is_baseline?'*':''),fmt(d.estimate,5,true),ci(d.ci95,4),
   `${r.train_gate_passed?'да':'нет'} / ${r.validation_gate_passed?'да':'нет'}`];})];
 table(s,values,{x:56,y:245,w:720,h:352,widths:[70,150,300,200],fontsize:15});
 text(s,'Baseline key',`* ${a.baseline_candidate_id} — базовая калибровка`,56,620,720,29,16,C.muted);
 box(s,'Acceptance surface',818,245,406,252,C.pale,'none',10);
 text(s,'Panel heading','Правило допуска',838,264,366,36,21,C.navy,true);
 formula(s,'gate',mathDir,834,319,374,60);
 formula(s,'acf_gate',mathDir,834,400,374,54);
 text(s,'Failure rule','Дополнительно требуем отсутствие сбоев',838,462,366,26,13,C.muted);
 text(s,'Gate result',`${a.validation_gate_passed_count} из ${a.candidate_count}`,818,523,406,57,32,C.navy,true);
 text(s,'Gate scope','прошли validation-фильтр.\nЭто не перебор всех возможных калибровок',818,587,406,67,17,C.ink);
 return s;
}

function literature(p,n,e,content,assets){
 const s=header(p,n,content,'Источники обосновывают правила и методы. Знак результата определяет эксперимент',
  'Полные ссылки и DOI указаны в заметках. Помощь ИИ от OpenAI раскрыта в отчёте и репозитории',assets);
 table(s,[['Источник','Для чего нужен'],['Black–Scholes, 1973','Дельта call'],
  ['Foster–Nelson, 1996','Скользящая оценка риска'],['Schmitt–Westerhoff, 2017','Координация шумовых заявок'],
  ['Frey–Stremme, 1997','Обратная связь хеджирования'],['Morris et al., 2019','Планирование симуляций'],
  ['Romano–Wolf, 2005','Совместные интервалы']],
  {x:56,y:245,w:720,h:343,widths:[355,365],fontsize:16});
 text(s,'Panel heading','Пределы вывода',825,251,399,39,22,C.navy,true);
 text(s,'Scope 1','Память означает конечное окно\nиз 10 или 120 наблюдений',825,313,399,66,18,C.ink);
 text(s,'Scope 2','Параметры фиксированы.\nМодель недооценивает хвосты\nи часть зависимости доходностей',825,403,399,97,18,C.ink);
 text(s,'Scope 3','Нет стакана, комиссий\nи лимитов капитала',825,532,399,66,18,C.ink);
 text(s,'Scope conclusion','Статистическая точность описывает условную модель. Универсальное лучшее окно не установлено',56,621,1168,41,17,C.navy,true);
 return s;
}

/** Adds one numbered reserve slide to the caller's existing presentation. */
export function buildReserve(p,n,e,content,assets,mathDir){
 if(!e?.legacy||!mathDir)throw new Error('Versioned evidence and formula directory are required');
 const builders={14:exposure,15:factorial,16:allContrasts,17:timing,18:horizons,
  19:formulas,20:controls,21:calibrations,22:literature};
 if(!builders[n])throw new RangeError('Reserve slides are numbered 14..22');
 return builders[n](p,n,e,content,assets,mathDir);
}
