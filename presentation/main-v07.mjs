/** Presentation v0.7: explain the fixed research without adding calculations. */
import fs from 'node:fs';
import {buildBatch,body,text,box,line,arrow,forest,chartAxes,C,FONT,fmt,signed,ci} from './deck.mjs';
const NONE={style:'solid',fill:'none',width:0};
const exact=(s,name)=>{const a=s.shapes.items.filter(x=>x.name===name);if(a.length!==1)throw new Error(`Expected one ${name}`);return a[0];};
function math(s,dir,name,x,y,w,h){
 return s.images.add({name:'Equation '+name,blob:fs.readFileSync(`${dir}/${name}.png`),contentType:'image/png',
  alt:JSON.parse(fs.readFileSync(`${dir}/sources.json`,'utf8'))[name].latex,
  position:{left:x,top:y,width:w,height:h},fit:'contain'});
}
function row(a,name,color=C.navy){return {name,color,value:a.estimate_percentage_points,
 low:a.interval_percentage_points[0],high:a.interval_percentage_points[1]};}

export async function buildMain({presentation:p,input}){
 const {assets,evidence:e,content,mathDir}=input;
 let map={};
 if(input.reuseFirstNine){
  if(p.slides.items.length!==9)throw new Error('Exactly nine retained slides required');
  p.slides.items.forEach((s,i)=>map[i+1]=s.id);
 }else{
  ({map}=await buildBatch({presentation:p,input:{assets,content,evidence:e.legacy,indices:[1,2,3,4,5,6,7,8,9]}}));
 }
 const slide2=p.slides.getItem(1);
 exact(slide2,'Delta before').text='';exact(slide2,'Delta after').text='';
 math(slide2,mathDir,'delta_before',735,315,195,62);
 math(slide2,mathDir,'delta_after',1000,315,195,62);
 exact(p.slides.getItem(8),'Source').text='800 независимых сценариев. Контрольная история: влияние сделок хеджа на цену отключено, торговля продолжается';
 exact(p.slides.getItem(4),'Metric 1').text='Обычные перестройки хеджа\nбез открытия и перевыпуска';
 const h2unit=exact(p.slides.getItem(6),'H2 units');
 h2unit.text='к окну 120 дней;\nобычные перестройки';
 h2unit.position={left:869,top:371,width:330,height:44};
 h2unit.text.style={typeface:FONT,fontSize:'12.5pt',color:C.white,insets:0,verticalAlignment:'top',wrap:'square'};
 let s=body(p,10,content.slides[9].title,
  'Меняем источник истории одного канала; другой канал использует собственную историю',
  '800 сценариев. Показаны 2 из 5 сравнений с одновременными 95% интервалами; вся семья — в резерве',assets);
 const rr=[row(e.precision.estimates.R1,'Координация заявок'),row(e.precision.estimates.S1,'Оценка дилера',C.purple)];
 forest(s,rr,{left:360,top:264,width:575,height:268,min:-.06,max:.26,step:.08});
 rr.forEach((r,i)=>{text(s,`Channel ${i}`,r.name,56,297+i*120,300,66,21,C.navy,true);
  text(s,`Channel result ${i}`,`${signed(r.value)}  ${ci([r.low,r.high])}`,56,365+i*120,330,38,16,C.muted);});
 text(s,'Main mechanism unit','Изменение разницы «10 − 120», п.п. годовой волатильности',357,550,840,38,15,C.muted);
 box(s,'Mechanism implication',972,263,252,268,C.navy,'none',10);
 text(s,'Positive channel','Координация:\nэффект\nположителен',993,288,210,100,18,C.white,true);
 text(s,'Uncertain channel','Оценка дилера:\nзнак не\nопределён',993,412,210,95,18,C.white);
 text(s,'Conditional interpretation','Это условные сравнения внутри модели, а не доли причин рыночной волатильности',56,614,1168,42,18,C.muted);
 map[10]=s.id;

 s=body(p,11,content.slides[10].title,
  'Одинаковая длина: 1 509 доходностей S&P 500 и каждой из 500 модельных историй',
  'FRED, 2017–2022. Модель: медиана и центральные 95% отдельных историй; это не доверительный интервал среднего',assets);
 const panelDefs=[['realized_volatility','Волатильность','% годовых',100,30,10,'0'],
  ['excess_kurtosis','Тяжесть хвостов','эксцесс',1,18,6,'0'],
  ['abs_acf_1_5','Кластеризация','ACF |r|, средняя по лагам 1–5',1,.5,.1,'0.0']];
 const m=e.adequacy.model.baseline500['50'].train.moments;
 panelDefs.forEach(([key,title,unit,scale,max,step,format],i)=>{
  const x=56+i*399,v=m[key],actual=e.adequacy.empirical.train.moments[key]*scale;
  text(s,`Adequacy heading ${i}`,title,x,239,370,37,22,C.navy,true);
  text(s,`Adequacy unit ${i}`,unit,x,283,370,30,14,C.muted);
  const series=[
   {name:'Центральные 95% модельных историй',xValues:[1,1],values:v.individual_range.map(z=>z*scale),line:{style:'solid',fill:C.navy,width:4},marker:{symbol:'none'}},
   {name:'Медиана модели',xValues:[1],values:[v.median*scale],line:NONE,marker:{symbol:'circle',size:10,fill:C.navy,line:NONE}},
   {name:'Историческая выборка',xValues:[2],values:[actual],line:NONE,marker:{symbol:'diamond',size:11,fill:C.purple,line:NONE}}];
  s.charts.add('scatter',{position:{left:x,top:319,width:370,height:263},series,scatterOptions:{style:'lineWithMarkers'},
   hasLegend:false,chartFill:C.white,chartLine:NONE,plotAreaFill:C.white,plotAreaLine:NONE,
   xAxis:{visible:false,min:.4,max:2.6,majorGridlines:null,line:NONE},
   yAxis:{...chartAxes(),min:0,max,majorUnit:step,numberFormatCode:format,position:'left'}});
  text(s,`Model axis ${i}`,'Модель',x+80,584,115,29,14,C.navy,false,{alignment:'center'});
  text(s,`Data axis ${i}`,'Данные',x+221,584,115,29,14,C.purple,false,{alignment:'center'});
 });
 text(s,'Adequacy interpretation','Модель недооценивает тяжесть хвостов и краткосрочную кластеризацию',56,626,1168,34,18,C.navy,true);
 map[11]=s.id;

 s=body(p,12,content.slides[11].title,
  'Отдельный эксперимент: меняем наблюдаемую дилером цену. Исполнение сделки остаётся прежним',
  '400 сценариев. Две точки — описательные средние; интервал парного изменения совместный для семьи из 3 сравнений',assets);
 const post=e.timing.descriptive_D.D_post_background_own,start=e.timing.descriptive_D.D_start_own,t=e.timing.estimates.T_own;
 const options=[['После фоновых заявок',post],['В начале дня',start]];
 options.forEach(([label,a],i)=>{
  const x=56+i*611;box(s,`Timing panel ${i}`,x,245,557,244,i===0?C.navy:C.lav,'none',12);
  text(s,`Quote choice ${i}`,label,x+25,268,507,55,23,i===0?C.white:C.navy,true);
  text(s,`Window effect ${i}`,signed(a.estimate_percentage_points),x+25,338,507,65,41,i===0?C.lime:C.navy,true);
  text(s,`Window effect unit ${i}`,'п.п. разницы «10 − 120 дней»',x+25,424,507,43,20,i===0?C.white:C.ink);
 });
 text(s,'Timing paired result',`Парное изменение: ${signed(t.estimate_percentage_points)} п.п.`,56,523,650,48,27,C.navy,true);
 text(s,'Timing interval',`95% интервал ${ci(t.interval_percentage_points)}`,742,530,482,46,22,C.navy);
 text(s,'Timing interpretation','Величина эффекта зависит от правила модели. Нулевой эффект при цене начала дня не доказан',56,605,1168,55,19,C.ink);
 map[12]=s.id;

 s=p.slides.add({width:1280,height:720});s.background.fill=C.navy;
 text(s,'Title',content.slides[12].title,56,75,1168,90,31,C.white,true);
 text(s,'Conclusion mechanism','Короткое окно может усиливать\nколебания через хедж\nи координацию заявок',56,225,1168,170,35,C.white,true);
 line(s,'Conclusion rule',56,435,1224,435,C.purple,1);
 text(s,'Conclusion limitation','Но результат чувствителен к цене, которую видит дилер,\nа модель неполно воспроизводит реальные доходности',56,474,1168,105,23,C.lav);
 text(s,'Practical scope','Универсальное «лучшее окно» по этому эксперименту выбрать нельзя',56,617,1168,60,22,C.lime,true);
 map[13]=s.id;
 return {map};
}
