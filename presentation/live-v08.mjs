/** Translate the existing saved deck in place, retaining every slide ID. */
import fs from 'node:fs/promises';
import path from 'node:path';
import {fileURLToPath,pathToFileURL} from 'node:url';
import {applyEnglishV08} from './english-v08.mjs';

const root=path.dirname(path.dirname(fileURLToPath(import.meta.url)));

export async function applyLiveEnglishV08({presentation:p}){
 const content=JSON.parse(await fs.readFile(root+'/docs/presentation-content-v08-en.json','utf8'));
 const oldMath=JSON.parse(await fs.readFile(root+'/presentation/math-v07/sources.json','utf8'));
 const newMath=JSON.parse(await fs.readFile(root+'/presentation/math-v08/sources.json','utf8'));
 const skill=process.env.PRESENTATIONS_SKILL_DIR;
 const {makeSpeakerNotesParagraphs}=await import(pathToFileURL(skill+'/container_tools/artifact_tool_utils.mjs'));
 if(p.slides.items.length!==22)throw new Error('Expected the verified 22-slide source deck');
 const ids=p.slides.items.map(s=>s.id);
 const changed=await applyEnglishV08(p,content);
 const slide=p.slides.getItem(1);
 for(const name of ['delta_before','delta_after']){
  const images=slide.images.items.filter(im=>[oldMath[name].latex,newMath[name].latex].includes(im.alt));
  if(images.length!==1)throw new Error('Expected one formula '+name);
  const im=images[0],frame=im.frame,crop=im.crop,fit=im.fit;
  im.replace({blob:new Uint8Array(await fs.readFile(root+'/presentation/math-v08/'+name+'.png')),
   contentType:'image/png',alt:newMath[name].latex});
  im.frame=frame;im.crop=crop;im.fit=fit;
 }
 for(let i=0;i<22;i++){
  const d=content.slides[i];
  p.slides.getItem(i).speakerNotes.text=makeSpeakerNotesParagraphs({
   cues:[d.speaker_notes],sources:d.source_ids.map(id=>JSON.stringify(content.sources[id]))});
 }
 if(JSON.stringify(ids)!==JSON.stringify(p.slides.items.map(s=>s.id)))throw new Error('Slide identity changed');
 return {slides:22,language:'en',main:13,backup:9,seconds:600,
  translationCounts:Object.fromEntries(Object.entries(changed||{}).filter(([,v])=>typeof v==='number'))};
}
