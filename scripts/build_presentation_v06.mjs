/** Rebuild the editable slides from frozen evidence. OpenAI tools assisted, 2026-12-09.
 * Requires the documented @oai/artifact-tool runtime. No economic calculations.
 */
import fs from 'node:fs/promises';
import path from 'node:path';
import {fileURLToPath} from 'node:url';
import {buildBatch,roundChartData} from '../presentation/deck.mjs';
import {buildBackup} from '../presentation/backup.mjs';
const root=path.dirname(path.dirname(fileURLToPath(import.meta.url)));
const outArg=process.argv.indexOf('--out');
const out=path.resolve(outArg>=0?process.argv[outArg+1]:path.join(root,'build/presentation-v06'));
const {Presentation,PresentationFile}=await import(process.env.ARTIFACT_TOOL_MODULE||'@oai/artifact-tool');
const content=JSON.parse(await fs.readFile(path.join(root,'docs/presentation-content-v06.json'),'utf8'));
const evidence=JSON.parse(await fs.readFile(path.join(root,'presentation/evidence.json'),'utf8'));
const assets=path.join(root,'presentation/assets');
const p=Presentation.create({slideSize:{width:1280,height:720}});
if(p.slides.items.length)throw new Error('Expected an empty new presentation');
const {map}=await buildBatch({presentation:p,input:{assets,content,evidence,indices:Array.from({length:13},(_,i)=>i+1),map:{}}});
for(let n=14;n<=19;n++)map[n]=buildBackup(p,n,evidence,content,assets).id;
for(let n=1;n<=19;n++){
 const s=p.resolve('sl/'+map[n]), d=content.slides[n-1];
 s.speakerNotes.text=d.speaker_notes+'\n\nИсточники:\n'+d.source_ids.map(id=>JSON.stringify(content.sources[id])).join('\n');
}
roundChartData(p);
await fs.mkdir(out,{recursive:true});
await(await PresentationFile.exportPptx(p)).save(path.join(out,'slides.pptx'));
if(process.argv.includes('--render')){
 for(let i=0;i<19;i++){
  const png=await p.export({slide:p.slides.getItem(i),format:'png'});
  await fs.writeFile(path.join(out,`slide-${String(i+1).padStart(2,'0')}.png`),new Uint8Array(await png.arrayBuffer()));
 }
}
console.log(JSON.stringify({pptx:path.join(out,'slides.pptx'),slides:19,main:13,backup:6,seconds:content.main_duration_seconds}));
