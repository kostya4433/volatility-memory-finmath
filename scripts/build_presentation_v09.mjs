// Prepared with OpenAI tools, 2026-12-10; assistance disclosed in SOURCE_NOTES.md.
/** Build the simplified English defense over unchanged v0.7 scientific evidence. */
import fs from 'node:fs/promises';
import path from 'node:path';
import {fileURLToPath,pathToFileURL} from 'node:url';
import {buildMain} from '../presentation/main-v07.mjs';
import {buildReserve} from '../presentation/reserve-v07.mjs';
import {roundChartData} from '../presentation/deck.mjs';
import {applyEnglishV08} from '../presentation/english-v08.mjs';
import {simplifyV09} from '../presentation/simplify-v09.mjs';
const root=path.dirname(path.dirname(fileURLToPath(import.meta.url)));
const {Presentation,PresentationFile}=await import(process.env.ARTIFACT_TOOL_MODULE||'@oai/artifact-tool');
const skill=process.env.PRESENTATIONS_SKILL_DIR;
const {makeSpeakerNotesParagraphs}=await import(pathToFileURL(path.join(skill,'container_tools/artifact_tool_utils.mjs')));
const content=JSON.parse(await fs.readFile(path.join(root,'docs/presentation-content-v07.json'),'utf8'));
const english=JSON.parse(await fs.readFile(path.join(root,'docs/presentation-content-v08-en.json'),'utf8'));
const simplified=JSON.parse(await fs.readFile(path.join(root,'docs/presentation-content-v09-en.json'),'utf8'));
const evidence=JSON.parse(await fs.readFile(path.join(root,'presentation/evidence-v07.json'),'utf8'));
const assets=path.join(root,'presentation/assets'),mathDir=path.join(root,'presentation/math-v08');
const outIndex=process.argv.indexOf('--out');
const out=path.resolve(outIndex>=0?process.argv[outIndex+1]:path.join(root,'build/presentation-v09'));
const p=Presentation.create({slideSize:{width:1280,height:720}});
await buildMain({presentation:p,input:{assets,mathDir,evidence,content}});
for(let n=14;n<=22;n++)buildReserve(p,n,evidence,content,assets,mathDir);
const translation=await applyEnglishV08(p,english);
const simplification=simplifyV09(p,simplified,evidence);
for(let i=0;i<22;i++){
 const d=simplified.slides[i];p.slides.getItem(i).speakerNotes.text=makeSpeakerNotesParagraphs({
  cues:[d.speaker_notes],sources:d.source_ids.map(id=>JSON.stringify(simplified.sources[id]))});
}
roundChartData(p);
await fs.mkdir(out,{recursive:true});
await fs.writeFile(path.join(out,'translation-audit.json'),JSON.stringify({translation,simplification},null,2));
const inspection=await p.inspect({select:'$.slides[*]',include:['id','index','elements.id','elements.name','elements.kind','elements.text','elements.alt','notes.text']});
await fs.writeFile(path.join(out,'english-content.ndjson'),inspection.ndjson);
await(await PresentationFile.exportPptx(p)).save(path.join(out,'slides.pptx'));
if(process.argv.includes('--render'))for(let i=0;i<22;i++){
 const slide=p.slides.getItem(i);
 const layout=await slide.export({format:'layout'});
 await fs.writeFile(path.join(out,`slide-${String(i+1).padStart(2,'0')}.layout.json`),await layout.text());
 const png=await p.export({slide,format:'png'});
 await fs.writeFile(path.join(out,`slide-${String(i+1).padStart(2,'0')}.png`),new Uint8Array(await png.arrayBuffer()));
}
console.log(JSON.stringify({pptx:path.join(out,'slides.pptx'),slides:22,main:12,backup:10,seconds:600}));
