// Prepared with OpenAI tools, 2026-12-10; assistance disclosed in SOURCE_NOTES.md.
/** Apply the same small edits and reorder to the existing saved native deck. */
import fs from 'node:fs/promises';
import path from 'node:path';
import {fileURLToPath,pathToFileURL} from 'node:url';
import {simplifyV09} from './simplify-v09.mjs';
const root=path.dirname(path.dirname(fileURLToPath(import.meta.url)));
export async function applyLiveV09({presentation:p}){
 const content=JSON.parse(await fs.readFile(root+'/docs/presentation-content-v09-en.json','utf8'));
 const evidence=JSON.parse(await fs.readFile(root+'/presentation/evidence-v07.json','utf8'));
 const skill=process.env.PRESENTATIONS_SKILL_DIR;
 const {makeSpeakerNotesParagraphs}=await import(pathToFileURL(skill+'/container_tools/artifact_tool_utils.mjs'));
 const receipt=simplifyV09(p,content,evidence);
 for(let i=0;i<22;i++){
  const d=content.slides[i];p.slides.getItem(i).speakerNotes.text=makeSpeakerNotesParagraphs({
   cues:[d.speaker_notes],sources:d.source_ids.map(id=>JSON.stringify(content.sources[id]))});
 }
 return receipt;
}
