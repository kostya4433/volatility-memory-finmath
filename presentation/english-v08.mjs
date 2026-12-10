/** English presentation layer over the frozen 22-slide v0.7 model.
 * Changes labels and presenter notes only. Formulas and numerical series are
 * supplied by the caller and are not recalculated here.
 */
const CYRILLIC = /[\u0400-\u04ff]/u;
const own = (o,k) => Object.prototype.hasOwnProperty.call(o,k);
function getAxis(chart,key) {
  try { return chart[key]; }
  catch(error) {
    if (/Chart has no .* axis/.test(error.message)) return undefined;
    throw error;
  }
}

function translate(value, content) {
  const text = String(value ?? '');
  if (own(content.translations, text)) return content.translations[text];
  if (text.endsWith(' interval')) return translate(text.slice(0,-9),content)+' interval';
  if (/^95% интервал, e=/.test(text)) return text.replace('95% интервал, e=','95% CI, e=');
  let result = text;
  if (/^\d+ дн\.$/.test(result)) result=result.replace(' дн.',Number.parseInt(result,10)===1?' day':' days');
  // Only still-untranslated numeric labels are localised. Exact translations
  // above already use English decimal/thousands punctuation.
  result=result.replace(/п\.п\./g,'pp');
  if (/^[\s\dD₀₁₂₃₄₅₆₇₈₉.,;\[\]+−%*()\-pp]+$/u.test(result)) {
    result=result.replace(/(\d),(\d)/g,'$1.$2').replace(/;\s*(?=[+−\-]?\d)/g,', ');
  }
  if (CYRILLIC.test(result)) throw new Error(`Untranslated presentation text: ${text}`);
  return result;
}

const numbers = p => p.slides.items.map(s => s.charts.items.map(c => ({
  values:c.series.items.map(x=>x.values), xValues:c.series.items.map(x=>x.xValues),
  axes:['xAxis','yAxis','secondaryXAxis','secondaryYAxis'].map(k=>{
    const a=getAxis(c,k);return a?{min:a.min,max:a.max,majorUnit:a.majorUnit,minorUnit:a.minorUnit}:null;
  }),
})));

function owners(p) {
  const result=p.slides.items.map((item,index)=>({item,slide:index+1,key:`slide-${index+1}`}));
  const seen=new Set();
  for(const [kind,collection] of [['master',p.masters],['layout',p.layouts]]) {
    for(const item of collection.items)if(!seen.has(item.id)){
      result.push({item,slide:null,key:`${kind}-${item.id}`});seen.add(item.id);
    }
  }
  return result;
}

/** Read all editable text and ALT for an independent language review. */
export function extractEnglishV08(p,content) {
  const result=[];
  for(const {item,slide,key} of owners(p)) {
    const entries=[];
    for(const shape of item.shapes.items) {
      const text=String(shape.text);if(text)entries.push({kind:'shape',name:shape.name,text});
    }
    for(const [index,table] of item.tables.items.entries()) {
      const dimensions=content.table_dimensions[String(slide)]?.[index];
      if(!dimensions)throw new Error(`Missing table dimensions for ${key}/${index}`);
      for(let r=0;r<dimensions[0];r++)for(let c=0;c<dimensions[1];c++)
        entries.push({kind:'table',table:index,row:r,column:c,text:String(table.getCell(r,c).text)});
    }
    for(const [index,chart] of item.charts.items.entries()) {
      if(typeof chart.title==='string'&&chart.title)entries.push({kind:'chart_title',chart:index,text:chart.title});
      for(const [j,series] of chart.series.items.entries())entries.push({kind:'series_name',chart:index,series:j,text:series.name||''});
      for(const [j,text] of (chart.categories||[]).entries())entries.push({kind:'category',chart:index,index:j,text:String(text)});
      for(const axis of ['xAxis','yAxis','secondaryXAxis','secondaryYAxis'])if(typeof getAxis(chart,axis)?.title==='string')
        entries.push({kind:'axis_title',chart:index,axis,text:getAxis(chart,axis).title});
    }
    for(const im of item.images.items)entries.push({kind:'image_alt',id:im.id,text:im.alt||''});
    if(slide)entries.push({kind:'speaker_notes',text:String(item.speakerNotes.text)});
    result.push({key,slide,entries});
  }
  return result;
}

/** Keep every slide, shape, chart vector and table cell in its original place. */
export function applyEnglishV08(p,content) {
  if(content.language!=='en'||content.slides?.length!==22||p.slides.items.length!==22)
    throw new Error('Expected the final 22-slide English content and v0.7 model.');
  if(content.new_market_simulations!==0||content.new_hypothesis_tests!==0)
    throw new Error('Translation must not introduce new scientific work.');
  const before=JSON.stringify(numbers(p));
  const slideIds=p.slides.items.map(s=>s.id);
  let translatedShapes=0,translatedCells=0,translatedSeries=0;
  for(const {item,slide,key} of owners(p)) {
    for(const shape of item.shapes.items) {
      const old=String(shape.text);if(!old)continue;
      const next=translate(old,content);
      if(next!==old){shape.text=next;translatedShapes++;}
    }
    for(const [index,table] of item.tables.items.entries()) {
      const dimensions=content.table_dimensions[String(slide)]?.[index];
      if(!dimensions||table.rows.length!==dimensions[0])throw new Error(`Unexpected table on ${key}`);
      for(let r=0;r<dimensions[0];r++)for(let c=0;c<dimensions[1];c++) {
        const cell=table.getCell(r,c),old=String(cell.text),next=translate(old,content);
        if(old!==next){cell.value=next;translatedCells++;}
      }
    }
    for(const chart of item.charts.items) {
      if(typeof chart.title==='string'&&chart.title)chart.title=translate(chart.title,content);
      if(Array.isArray(chart.categories))chart.categories=chart.categories.map(v=>translate(v,content));
      for(const series of chart.series.items)if(series.name){const old=series.name;series.name=translate(old,content);if(series.name!==old)translatedSeries++;}
      for(const axis of ['xAxis','yAxis','secondaryXAxis','secondaryYAxis']) {
        if(typeof getAxis(chart,axis)?.title==='string')chart[axis]={title:translate(getAxis(chart,axis).title,content)};
      }
    }
    for(const image of item.images.items)if(image.alt)image.alt=translate(image.alt,content);
    if(slide) {
      const spec=content.slides[slide-1];
      if(spec.number!==slide)throw new Error('English slide order mismatch');
      item.speakerNotes.text=spec.speaker_notes+'\n\nSources\n'+spec.source_ids
        .map(id=>JSON.stringify({id,...content.sources[id]})).join('\n');
    }
  }
  // These two narrow labels use line breaks so the English stays legible at
  // the existing font size. Other text is authored to fit its original frame.
  const cover=p.slides.getItem(0).shapes.items.find(s=>s.name==='Title');
  if(!cover||String(cover.text)!=='Volatility memory\nand delta hedging')throw new Error('Unexpected translated cover title');
  const extraction=extractEnglishV08(p,content);
  const bad=[];
  for(const o of extraction)for(const e of o.entries) {
    // Immutable local citation paths may retain their original file names.
    const checked=e.kind==='speaker_notes'?e.text.replace(/"path":"[^"]*"/g,'"path":""'):e.text;
    if(CYRILLIC.test(checked))bad.push({owner:o.key,...e});
  }
  if(bad.length)throw new Error('Remaining Cyrillic: '+JSON.stringify(bad));
  if(before!==JSON.stringify(numbers(p)))throw new Error('Translation changed numerical chart data or axis ranges.');
  if(JSON.stringify(slideIds)!==JSON.stringify(p.slides.items.map(s=>s.id)))throw new Error('Translation changed slide identities.');
  return {slides:22,translatedShapes,translatedCells,translatedSeries,
    language:'en',chart_numbers_unchanged:true,slide_ids_unchanged:true,
    new_market_simulations:0,new_hypothesis_tests:0};
}
