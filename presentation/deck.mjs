/** Editable presentation, based on frozen research v0.5. Layout/code assisted by OpenAI tools, 2026-12-09. */
import fs from 'node:fs';
export const C={navy:'#102D69',ink:'#1F2A44',lav:'#DFC7F2',purple:'#8274A6',lime:'#DCFF05',muted:'#5F6A8C',pale:'#F3F4F8',grid:'#DFE3ED',white:'#FFFFFF'};
export const FONT='Arial';
export const fmt=(x,n=3)=>Number(x).toFixed(n).replace('.',',');
export const signed=(x,n=3)=>(x>0?'+':'')+fmt(x,n);
export const ci=(a,n=3)=>'['+fmt(a[0],n)+'; '+fmt(a[1],n)+']';
const none={style:'solid',fill:'none',width:0};
export function text(s,name,value,x,y,w,h,size=20,color=C.ink,bold=false,extra={}) {
 const t=s.shapes.add({name,geometry:'textbox',position:{left:x,top:y,width:w,height:h},fill:'none',line:none});
 t.text=value; t.text.style={typeface:FONT,fontSize:`${size}pt`,color,bold,verticalAlignment:'top',alignment:'left',insets:0,autoFit:'none',wrap:'square',...extra}; return t;
}
export function box(s,name,x,y,w,h,fill=C.pale,lineColor='none',radius=0){return s.shapes.add({name,geometry:radius?'roundRect':'rect',position:{left:x,top:y,width:w,height:h},fill,line:{style:'solid',fill:lineColor,width:lineColor==='none'?0:1},...(radius?{borderRadius:radius}:{})});}
export function line(s,name,x1,y1,x2,y2,color=C.grid,width=1,dash='solid'){
 return s.shapes.add({name,geometry:'custom',position:{left:Math.min(x1,x2),top:Math.min(y1,y2),width:Math.max(1,Math.abs(x2-x1)),height:Math.max(1,Math.abs(y2-y1))},fill:'none',line:{style:dash,fill:color,width},customPaths:[{width:Math.max(1,Math.abs(x2-x1)),height:Math.max(1,Math.abs(y2-y1)),commands:[{moveTo:{x:x1<=x2?0:Math.abs(x2-x1),y:y1<=y2?0:Math.abs(y2-y1)}},{lineTo:{x:x1<=x2?Math.abs(x2-x1):0,y:y1<=y2?Math.abs(y2-y1):0}}]}]});
}
export function arrow(s,name,x1,y1,x2,y2,color=C.navy,width=2){
 line(s,name,x1,y1,x2,y2,color,width);
 const a=Math.atan2(y2-y1,x2-x1), len=10;
 line(s,name+' head1',x2,y2,x2-len*Math.cos(a-0.48),y2-len*Math.sin(a-0.48),color,width);
 line(s,name+' head2',x2,y2,x2-len*Math.cos(a+0.48),y2-len*Math.sin(a+0.48),color,width);
}
export function setup(p,assets){
 p.theme.defaultFont=FONT;
 p.theme.colorScheme={name:'FinMath reference palette',themeColors:{accent1:C.navy,accent2:C.purple,accent3:C.lime,accent4:C.lav,accent5:C.muted,accent6:'#8FA800',bg1:C.white,bg2:C.pale,tx1:C.ink,tx2:C.muted,dk1:C.ink,dk2:C.navy,lt1:C.white,lt2:C.pale,hlink:C.navy,folHlink:C.purple}};
 const master=p.masters.add('Research body');
 master.images.add({blob:fs.readFileSync(assets+'/hse_logo_navy.png'),contentType:'image/png',alt:'НИУ ВШЭ',position:{left:56,top:28,width:43,height:43},fit:'contain'});
 text(master,'Course','Финансовая математика',112,40,600,26,11,C.muted);
 const layout=p.layouts.add('Research finding'); layout.setParentLayoutId(master.id);
 const ph=layout.placeholders.add({type:'title',index:0,geometry:'textbox',position:{left:56,top:100,width:1168,height:70},text:''});
 ph.name='Title'; ph.text.style={typeface:FONT,fontSize:'30pt',bold:true,color:C.navy,insets:0,wrap:'none'};
 return {layoutId:layout.id};
}
export function body(p,n,title,subtitle,source,assets){
 const s=p.slides.add({width:1280,height:720,layout:'Research finding'}); s.background.fill=C.white;
 s.placeholders.getItem('title').text=title;
 text(s,'Page number',String(n).padStart(2,'0'),1175,40,49,26,12,C.navy,false,{alignment:'right'});
 if(subtitle)text(s,'Subtitle',subtitle,56,173,1168,54,17,C.muted);
 if(source)text(s,'Source',source,56,672,1120,27,10.5,C.muted);
 return s;
}
export function note(s,data){s.speakerNotes.text=(data?.notes||'')+'\n\n'+(data?.sources||[]).map(x=>typeof x==='string'?x:JSON.stringify(x)).join('\n');}
export function label(s,title,bodyText,x,y,w,color=C.navy){
 text(s,'Panel heading',title,x,y,w,42,21,color,true);text(s,'Explanation',bodyText,x,y+52,w,140,18,C.ink);
}
export function chartAxes(){return {textStyle:{typeface:FONT,fontSize:'14pt',fill:C.muted},line:{style:'solid',fill:C.grid,width:1},majorGridlines:{style:'solid',fill:C.grid,width:1}};}
export function forest(s,rows,opts={}){
 const {left=430,top=240,width=720,height=300,min=-.15,max=.35,step=.1}=opts;
 const series=[]; rows.forEach((r,i)=>{
 const y=rows.length-i;
 series.push({name:r.name+' interval',xValues:[r.low,r.high],values:[y,y],line:{style:'solid',fill:r.color||C.purple,width:3},marker:{symbol:'none'}});
 series.push({name:r.name,xValues:[r.value],values:[y],line:none,marker:{symbol:'circle',size:10,fill:r.color||C.navy,line:none}});
 });
 series.push({name:'Ноль',xValues:[0,0],values:[0.5,rows.length+.5],line:{style:'dashed',fill:C.muted,width:1.5},marker:{symbol:'none'}});
 const ch=s.charts.add('scatter',{position:{left,top,width,height},series,scatterOptions:{style:'lineWithMarkers'},hasLegend:false,chartFill:C.white,chartLine:none,plotAreaFill:C.white,plotAreaLine:none,xAxis:{...chartAxes(),min,max,majorUnit:step,numberFormatCode:'0.00',position:'bottom'},yAxis:{visible:false,min:.5,max:rows.length+.5,majorGridlines:null,line:none}});
 return ch;
}
export function nativeTable(s,values,{x=56,y=240,w=1168,h=360,widths,fontsize=17}={}){
 const t=s.tables.add({rows:values.length,columns:values[0].length,left:x,top:y,width:w,height:h,values,columnWidths:widths});
 t.borders.assign({style:'solid',fill:C.grid,width:1});
 for(let r=0;r<values.length;r++)for(let c=0;c<values[0].length;c++){
 const cell=t.getCell(r,c);cell.fill=r===0?C.navy:(r%2?C.white:C.pale);
 cell.text.style={typeface:FONT,fontSize:`${fontsize}pt`,color:r===0?C.white:C.ink,bold:r===0,insets:12,verticalAlignment:'middle',alignment:c===0?'left':'right'};
 }
 return t;
}
export function cover(p,assets){
 const s=p.slides.add({width:1280,height:720});s.background.fill={type:'gradient',gradientKind:'linear',angleDeg:20,stops:[{offset:0,color:'#0D2350'},{offset:100000,color:'#173978'}]};
 s.images.add({blob:fs.readFileSync(assets+'/hse_logo_white.png'),contentType:'image/png',alt:'НИУ ВШЭ',position:{left:65,top:56,width:90,height:90},fit:'contain'});
 text(s,'Course','Финансовая математика\nИсследовательский проект',182,73,650,65,17,C.white);
 text(s,'Title','Память волатильности\nи дельта-хеджирование',64,213,1120,156,42,C.white,true);
 text(s,'Subtitle','Как окно оценки меняет рынок?',64,389,1100,58,27,C.lime,true);
 text(s,'Approved topic','Short vs. Long Volatility Memory: Delta Hedging\nand Market Stability in an Agent-Based Market',64,472,1000,64,17,C.lav);
 text(s,'Authors','Константин Гладченко     Артем Варламов',64,583,1000,44,19,C.white);
 text(s,'Date','Москва, 2026',64,660,700,25,12,C.lav,false,{italic:true});
 s.images.add({blob:fs.readFileSync(assets+'/fkn_logo_white.png'),contentType:'image/png',alt:'ФКН',position:{left:1086,top:644,width:137,height:30},fit:'contain'});
 return s;
}
export function roundChartData(p){
 // Display-only precision compatible with embedded Excel workbooks.
 // Exact scientific values remain in presentation/evidence.json.
 for(const slide of p.slides.items)for(const ch of slide.charts.items)for(const ser of ch.series.items){
  if(Array.isArray(ser.values))ser.values=ser.values.map(v=>typeof v==='number'?Number(v.toPrecision(12)):v);
  if(Array.isArray(ser.xValues))ser.xValues=ser.xValues.map(v=>typeof v==='number'?Number(v.toPrecision(12)):v);
 }
}
export async function buildBatch({presentation:p,input}){
 const {assets,evidence:e,content,indices}=input;
 const tests=Object.fromEntries((e.primary_tests?.rows||[]).map(r=>[r.id,r]));
 if(!p.slides.items.length)setup(p,assets);
 const map={...(input.map||{})};
 for(const n of indices){
 if(map[n])continue;
 let s;
 if(n===1)s=cover(p,assets);
 else if(n===3){
 s=body(p,3,'10 и 120 дней дают разную оценку риска','Одинаковая история доходностей S&P 500. Меняем только длину окна','FRED SP500, 2022. Оценка на начало дня, только прошлые доходности. Иллюстрация оценивателя',assets);
 const z=e.volatility_memory_illustration;
 const rr=z.points||z.rows;
 // Data adapter is finalized against the checked evidence schema.
 if(rr){s.charts.add('line',{position:{left:56,top:252,width:790,height:350},categories:rr.map(r=>r.date),series:[{name:'10 дней',values:rr.map(r=>r.sigma_10_percent),line:{style:'solid',fill:C.navy,width:2.5},marker:{symbol:'none'}},{name:'120 дней',values:rr.map(r=>r.sigma_120_percent),line:{style:'solid',fill:C.purple,width:3},marker:{symbol:'none'}}],hasLegend:true,legend:{position:'bottom',textStyle:{typeface:FONT,fontSize:'15pt'}},xAxis:{...chartAxes(),visible:false,majorGridlines:null},yAxis:{...chartAxes(),min:0,max:45,majorUnit:15,numberFormatCode:'0"%"'},chartFill:C.white,chartLine:none});}
 label(s,'Короткое окно','Быстрее реагирует\nна недавние движения,\nно сильнее колеблется',893,265,330);
 label(s,'Длинное окно','Сглаживает оценку,\nно дольше сохраняет\nстарую информацию',893,442,330);
 text(s,'Chart unit','Оценка годовой волатильности, %',56,223,730,26,13,C.muted);
 for(const [name,value,date] of [['January','Январь','2022-01-03'],['July','Июль','2022-07-01'],['December','Декабрь','2022-12-01']]){const idx=rr.findIndex(r=>r.date===date);const x=114+idx/(rr.length-1)*715;text(s,name,value,x-50,605,100,28,12,C.muted,false,{alignment:'center'});}
 }
 else if(n===10){
 s=body(p,10,'Фоновая координация усиливает эффект окна','Как меняется разница «10 минус 120 дней»: два канала и их взаимодействие','200 независимых блоков. Одновременные 95% интервалы для трёх контрастов, 20 000 bootstrap-повторов',assets);
 const rows=[['C_rho','Координация заявок'],['C_sigma','Оценка дилера'],['C_interaction','Взаимодействие']].map(([id,name],i)=>{const a=e.mechanism.primary_contrasts.find(r=>r.id===id);return {name,value:a.estimate,low:a.ci95[0],high:a.ci95[1],color:i===0?C.navy:C.purple};});
 forest(s,rows,{left:350,top:245,width:555,height:307,min:-.15,max:.35,step:.1});
 rows.forEach((r,i)=>text(s,'Contrast label '+i,r.name,56,268+i*92,285,58,18,C.navy,i===0));
 box(s,'Main result',950,245,274,150,C.navy, 'none',12);
 text(s,'Estimate',signed(rows[0].value),972,268,230,65,34,C.lime,true);
 text(s,'Estimate unit','п.п. межоконной\nразницы',972,340,230,62,15,C.white);
 text(s,'Interpretation','Для двух других\nконтрастов интервалы\nвключают ноль',950,438,274,110,18,C.ink);
 text(s,'Axis label','Изменение разницы годовой волатильности, п.п.',345,584,600,32,14,C.muted);
 }
 else if(n===2){
 s=body(p,2,'Дельта-хедж превращает риск в сделки с акцией','Дилер продал call и держит акции, чтобы компенсировать изменение цены опциона','Black–Scholes (1973). Числовой пример условный, не результат симуляции',assets);
 text(s,'Position','10 call по одной акции',56,251,540,48,27,C.navy,true);
 text(s,'Explanation','Дельта показывает, как меняется стоимость\nодного call при изменении цены акции',56,314,620,85,20);
 const xx=[735,1000];
 ['До движения цены','После роста цены'].forEach((t,i)=>text(s,'Panel heading',t,xx[i],249,224,45,17,C.muted));
 text(s,'Delta before','Δ = 0,50',735,315,224,66,33,C.purple,true);
 text(s,'Delta after','Δ = 0,60',1000,315,224,66,33,C.navy,true);
 text(s,'Inventory before','5 акций',735,395,224,50,24,C.purple);
 text(s,'Inventory after','6 акций',1000,395,224,50,24,C.navy);
 arrow(s,'Price rise',937,352,983,352,C.navy,3);
 box(s,'Hedge result',56,483,1168,135,C.navy,'none',12);
 text(s,'Hedge action','Купить ещё 1 акцию',82,510,510,50,29,C.lime,true);
 text(s,'Feedback explanation','Покупка сама влияет на цену.\nТак возникает обратная связь',690,510,490,80,21,C.white);
 }
 else if(n===4){
 s=body(p,4,'100 агентов, две стадии изменения цены','Внутри одного дня сначала торгует фон рынка, затем дилеры корректируют хедж','Базовая ABM: 2 500 дней, 500 дней разогрева. Окно использует только завершённые дни',assets);
 const groups=[['30','Фундаментальные','Возврат к стоимости'],['30','Трендовые','Продолжение движения'],['20','Шумовые','Частично общие сигналы'],['20','Дилеры','Хедж проданных call']];
 groups.forEach((g,i)=>{const x=56+i*300;text(s,'Agent count '+i,g[0],x,245,250,70,37,i===3?C.navy:C.purple,true);text(s,'Panel heading',g[1],x,325,270,38,19,C.navy,true);text(s,'Agent rule '+i,g[2],x,372,278,52,16,C.muted);});
 const coords=[[56,265,'Фоновые\nзаявки'],[375,190,'Цена S*'],[619,285,'Сделка\nдельта-хеджа'],[958,266,'Итоговая\nцена S']];
 coords.forEach(([x,w,t],i)=>{box(s,'Stage '+i,x,470,w,112,i===2?C.navy:C.pale,'none',8);text(s,'Stage text '+i,t,x+18,492,w-36,76,23,i===2?C.white:C.navy,true,{alignment:'center'});if(i<3)arrow(s,'Stage arrow '+i,x+w+10,525,coords[i+1][0]-10,525,C.navy,2);});
 text(s,'Price caveat','Одна реакция дилера в день. Внешний резерв принимает встречные сделки',56,616,1168,32,16,C.muted);
 }
 else if(n===5){
 s=body(p,5,'Проверяем три исходные гипотезы','Сравнение окон 10 и 120 дней при одинаковых параметрах и внешних случайных сигналах','Гипотезы зафиксированы до расширенной серии. e — множитель объёма проданных опционов',assets);
 const rr=[['H1','Короткое окно повышает\nволатильность рынка','Колебания реализованной\nдоходности'],['H2','Короткое окно увеличивает\nоборот хеджирования','Объём сделок дилера\nв денежном выражении'],['H3','При большей экспозиции\nразница волатильности растёт','Средний линейный эффект\nпо пяти значениям e']];
 rr.forEach((r,i)=>{const y=249+i*126;box(s,'Hypothesis label '+i,56,y,96,88,i===0?C.navy:C.lav,'none',8);text(s,'H '+i,r[0],70,y+22,68,46,26,i===0?C.white:C.navy,true,{alignment:'center'});text(s,'Hypothesis '+i,r[1],185,y+3,598,83,23,C.navy,true);text(s,'Metric '+i,r[2],860,y+7,364,78,18,C.muted);if(i<2)line(s,'Separator '+i,185,y+107,1224,y+107,C.grid,1);});
 }
 else if(n===6){
 s=body(p,6,'Базовые параметры подбираем по S&P 500','Калибровка использует реальные дневные доходности. Правила хеджирования затем сравниваем отдельно','FRED SP500. 64 набора параметров, 3 финалиста. Период 2023–2025 уже использовался при разработке',assets);
 box(s,'History training',56,251,741,91,C.navy,'none',8);text(s,'History label','2017–2022',79,267,300,42,27,C.white,true);text(s,'Return count','1 509 доходностей',409,273,360,40,22,C.white);
 box(s,'History later',816,251,408,91,C.lav,'none',8);text(s,'Later dates','2023–2025',837,267,330,42,27,C.navy,true);
 label(s,'Какие свойства сравниваем','Уровень волатильности\nТяжесть хвостов доходностей\nКластеризация колебаний',56,389,588);
 label(s,'Что подбираем','Силу фундаментального спроса\nСилу следования тренду\nМасштаб шумовых заявок',688,389,536);
 text(s,'Fixed parameters','Во всех сравниваемых окнах параметры рынка остаются одинаковыми',56,612,1168,38,20,C.navy,true);
 }
 else if(n===7){
 s=body(p,7,'Короткое окно усиливает колебания и оборот','H1 и H2: 500 пар при e = 1. H3: 2 500 пар по пяти уровням экспозиции','v0.4. H1/H2: парные t-тесты. H3: регрессия HC3. Поправка Holm на три гипотезы',assets);
 text(s,'Panel heading','Годовая волатильность',56,246,760,40,23,C.navy,true);
 text(s,'Window levels',`10 дней: ${fmt(tests.H1.short_mean,2)}%      120 дней: ${fmt(tests.H1.long_mean,2)}%`,56,301,770,45,22);
 text(s,'H1 value',signed(tests.H1.estimate)+' п.п.',56,365,760,85,42,C.navy,true);
 text(s,'H1 interval','95% интервал: '+ci(tests.H1.ci95_bootstrap_t)+' п.п.',56,450,760,38,20,C.muted);
 text(s,'H1 meaning','Средняя разница положительна,\nеё 95% интервал не включает ноль',56,519,730,88,22,C.ink);
 box(s,'H2 surface',845,245,379,173,C.navy,'none',12);
 text(s,'H2 title','H2  Оборот хеджа',869,265,330,38,18,C.white,true);
 text(s,'H2 estimate',signed(tests.H2.relative_change_percent,2)+'%',869,311,330,62,34,C.lime,true);
 text(s,'H2 units','относительно длинного окна',869,376,330,31,14,C.white);
 box(s,'H3 surface',845,440,379,180,C.lav,'none',12);
 text(s,'H3 title','H3  Наклон по экспозиции',869,462,330,38,18,C.navy,true);
 text(s,'H3 estimate',signed(tests.H3.estimate),869,508,330,60,34,C.navy,true);
 text(s,'H3 units','п.п. на единицу e\n95% ДИ '+ci(tests.H3.ci95_bootstrap_t),869,563,330,50,14,C.ink);
 }
 else if(n===8){
 s=body(p,8,'Две обратные связи могут усилить эффект окна','В обоих каналах прошлые доходности влияют на последующие заявки','Координация шумовых заявок мотивирована Schmitt–Westerhoff (2017)',assets);
 box(s,'Price',56,362,260,116,C.navy,'none',10);text(s,'Price text','История\nдоходностей',77,385,218,78,23,C.white,true,{alignment:'center'});
 const yy=[246,491];
 yy.forEach((y,i)=>{arrow(s,'Branch '+i,317,420,460,420,C.navy,2);line(s,'Vertical branch '+i,460,420,460,y+57,C.navy,2);arrow(s,'To channel '+i,460,y+57,511,y+57,C.navy,2);});
 box(s,'Sigma channel',520,246,394,114,C.lav,'none',10);text(s,'Sigma text','Оценка риска дилера\nи его хедж',544,272,346,75,22,C.navy,true);
 box(s,'Rho channel',520,491,394,114,C.pale,'none',10);text(s,'Rho text','Согласованность\nшумовых заявок',544,517,346,75,22,C.navy,true);
 box(s,'Future price',1006,362,218,116,C.navy,'none',10);text(s,'Future text','Новая\nцена',1023,389,184,68,22,C.white,true,{alignment:'center'});
 arrow(s,'Sigma next',915,303,963,303,C.navy,2);line(s,'Sigma down',963,303,963,420,C.navy,2);arrow(s,'Price join',963,420,996,420,C.navy,2);
 arrow(s,'Rho next',915,548,963,548,C.navy,2);line(s,'Rho up',963,548,963,420,C.navy,2);
 text(s,'Rho explanation','Когда заявки чаще направлены в одну сторону, они хуже компенсируют друг друга',56,627,1168,31,16,C.muted);
 }
 else if(n===9){
 s=body(p,9,'Размыкаем связь с историей собственного рынка','Для каждого канала выбираем собственную историю или общую контрольную траекторию','200 независимых блоков. Контрольная история: влияние сделок хеджа на цену отключено, торговля продолжается',assets);
 box(s,'Donor history',56,253,473,133,C.navy,'none',10);text(s,'Donor label','Контрольная история',79,274,429,42,25,C.white,true);text(s,'Donor explanation','Цена без влияния хеджирующих заявок',79,330,429,43,17,C.white);
 box(s,'Own history',56,438,473,133,C.lav,'none',10);text(s,'Own label','Собственная история',79,459,429,42,25,C.navy,true);text(s,'Own explanation','Цена исследуемого рынка',79,515,429,43,17,C.ink);
 arrow(s,'Donor to sigma',538,318,695,318,C.navy,2);
 arrow(s,'Own to rho',538,504,695,504,C.purple,2);
 text(s,'Channel heading','Для каждого канала выбираем\nодин источник истории',702,241,522,62,20,C.navy,true);
 box(s,'Sigma receiver',702,318,522,104,C.pale,'none',10);text(s,'Sigma receiver label','Оценка волатильности дилера',724,342,478,54,23,C.navy,true);
 box(s,'Rho receiver',702,468,522,104,C.pale,'none',10);text(s,'Rho receiver label','Координация шумовых заявок',724,492,478,54,23,C.navy,true);
 line(s,'Other routing A',616,318,616,482,C.navy,1.5,'dashed');arrow(s,'Other routing B',616,482,692,482,C.navy,1.5);
 line(s,'Other routing C',655,504,655,394,C.purple,1.5,'dashed');arrow(s,'Other routing D',655,394,692,394,C.purple,1.5);
 text(s,'Intervention qualification','Текущая цена, контракты и торговые правила остаются собственными. История всегда прошлая',56,614,1168,50,17,C.muted);
 }
 else if(n===11){
 s=body(p,11,'Модели недостаёт хвостов и кластеризации','Повторная проверка базовой калибровки на новых симуляциях и той же исторической цели','Кандидат 50, 40 новых validation-прогонов. Эталон FRED: 2017–2022. У каждого графика своя шкала',assets);
 const panels=[{title:'Волатильность',unit:'% годовых',v:[20.237532832398505,20.2014],max:25,fmt:'0.0'},{title:'Эксцесс',unit:'тяжесть хвостов',v:[15.4619,1.5231],max:20,fmt:'0.0'},{title:'ACF |r|',unit:'средняя, лаги 1–5',v:[.427856,.208055],max:.5,fmt:'0.00'}];
 panels.forEach((a,i)=>{a.v=[e.calibration.baseline_model_vs_actual[i].actual,e.calibration.baseline_model_vs_actual[i].model_mean];const x=56+i*278;text(s,'Panel heading',a.title,x,247,256,39,20,C.navy,true);text(s,'Panel unit',a.unit,x,291,256,29,14,C.muted);s.charts.add('bar',{position:{left:x,top:339,width:260,height:258},categories:['Данные','Модель'],series:[{name:a.title,values:a.v,fill:C.navy,points:[{idx:0,fill:C.purple},{idx:1,fill:C.navy}]}],barOptions:{direction:'column',grouping:'clustered',gapWidth:90},hasLegend:false,chartFill:C.white,chartLine:none,xAxis:{...chartAxes(),majorGridlines:null,textStyle:{typeface:FONT,fontSize:'13pt',fill:C.muted}},yAxis:{...chartAxes(),min:0,max:a.max,numberFormatCode:a.fmt},dataLabels:{showValue:true,position:'outEnd',numberFormatCode:a.fmt,textStyle:{typeface:FONT,fontSize:'14pt',fill:C.navy,bold:true}}});});
 box(s,'Gate finding',925,247,299,150,C.navy,'none',12);text(s,'Gate count',`${e.calibration.validation_gate_passed_count} из ${e.calibration.candidate_count}`,951,272,247,68,35,C.lime,true);text(s,'Gate label','прошли наш фильтр',951,347,247,38,17,C.white);
 text(s,'Gate qualification','Это дополнительный\nфильтр точности,\nзаданный до этой серии',925,427,299,110,18,C.ink);
 text(s,'Gate limit','Проверены десять\nкалибровок, не всё\nпространство параметров',925,557,299,90,16,C.muted);
 }
 else if(n===12){
 s=body(p,12,'Результат относится к заданному условному рынку','Численная проверка реализации и эмпирическая применимость отвечают на разные вопросы','Отрицательные контроли и независимый аудит сохранённых траекторий: результаты v0.5',assets);
 box(s,'Verified header',56,247,560,64,C.navy,'none',8);text(s,'Panel heading','Что проверено',78,264,514,36,23,C.white,true);
 box(s,'Boundary header',664,247,560,64,C.lav,'none',8);text(s,'Panel heading','Что ограничивает вывод',686,264,514,36,23,C.navy,true);
 const a=['Сравнение окон на общих\nвнешних случайных сигналах','Исчезновение разницы цен\nпри отключении влияния хеджа','Учёт денег и акций, повторный\nрасчёт результатов из траекторий'];
 const b=['«Память» здесь — конечное окно\nоценки волатильности','Стабильность измеряем колебаниями.\nКризисы и ликвидность не проверялись','Нет стакана, комиссий и лимитов\nкапитала. Позиции дилеров условны'];
 a.forEach((t,i)=>text(s,'Verified '+i,t,78,345+i*99,514,77,20));b.forEach((t,i)=>text(s,'Boundary '+i,t,686,345+i*99,514,77,20));
 }
 else if(n===13){
 s=p.slides.add({width:1280,height:720});s.background.fill=C.navy;
 text(s,'Title','Окно действует через обратные связи',56,76,1168,73,32,C.white,true);
 text(s,'Main conclusion','В этой модели координация\nфоновых заявок усиливает\nэффект короткого окна',56,214,830,174,35,C.white,true);
 text(s,'Central effect',signed(e.mechanism.primary_contrasts.find(r=>r.id==='C_rho').estimate),950,231,275,70,39,C.lime,true);text(s,'Central unit','п.п. межоконной\nразницы',950,315,275,68,20,C.white);
 line(s,'Conclusion separator',56,437,1224,437,C.purple,1);
 text(s,'Remaining uncertainty','Дополнительный вклад оценки дилера остаётся неопределённым.\nРезультаты калибровки ограничивают перенос вывода на реальный рынок',56,477,1168,105,22,C.lav);
 text(s,'Final implication','Универсальное «лучшее окно» по этому эксперименту выбрать нельзя',56,613,1168,56,22,C.white,true);
 }

 else throw new Error('Unimplemented slide '+n);
 const d=content?.slides?.[n-1]; note(s,{notes:d?.speaker_notes,sources:(d?.source_ids||[]).map(id=>({id,...content.sources[id]}))});map[n]=s.id;
 }
 return {map,slides:p.slides.items.length};
}
