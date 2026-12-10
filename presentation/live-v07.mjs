/** Apply the approved v0.7 content to the existing viewer-bound deck. */
import fs from 'node:fs/promises';
import path from 'node:path';
import {fileURLToPath,pathToFileURL} from 'node:url';
import {buildMain} from './main-v07.mjs';
import {buildReserve} from './reserve-v07.mjs';
import {roundChartData} from './deck.mjs';
const root=path.dirname(path.dirname(fileURLToPath(import.meta.url)));
export async function applyLiveV07({presentation:p}){
 const evidence=JSON.parse(await fs.readFile(root+'/presentation/evidence-v07.json','utf8'));
 const content=JSON.parse(await fs.readFile(root+'/docs/presentation-content-v07.json','utf8'));
 const skill=process.env.PRESENTATIONS_SKILL_DIR;
 const {makeSpeakerNotesParagraphs}=await import(pathToFileURL(skill+'/container_tools/artifact_tool_utils.mjs'));
 if(p.slides.items.length!==19)throw new Error('Expected previous19-slide deck; inspect unexpected changes first');
 for(const s of p.slides.items.slice(9))p.delete('sl/'+s.id);
 await buildMain({presentation:p,input:{assets:root+'/presentation/assets',mathDir:root+'/presentation/math-v07',evidence,content,reuseFirstNine:true}});
 for(let n=14;n<=22;n++)buildReserve(p,n,evidence,content,root+'/presentation/assets',root+'/presentation/math-v07');
 for(let i=0;i<22;i++){
  const d=content.slides[i];p.slides.getItem(i).speakerNotes.text=makeSpeakerNotesParagraphs({
   cues:[d.speaker_notes],sources:d.source_ids.map(id=>JSON.stringify(content.sources[id]))});
 }
 roundChartData(p);
 return {slides:p.slides.items.length,main:13,backup:9,seconds:600};
}
