// Prepared with OpenAI tools, 2026-12-10; assistance disclosed in SOURCE_NOTES.md.
/** Validate editable charts, tables, workbook sources, fonts and package structure. */
import fs from 'node:fs/promises';
import path from 'node:path';
import {fileURLToPath,pathToFileURL} from 'node:url';
const root=path.dirname(path.dirname(fileURLToPath(import.meta.url)));
const skill=process.env.PRESENTATIONS_SKILL_DIR;
const python=process.env.PRESENTATION_PYTHON||'python3';
const {finalizePresentation}=await import(pathToFileURL(path.join(skill,'container_tools/artifact_tool_utils.mjs')));
const outIndex=process.argv.indexOf('--out');
const dir=outIndex>=0?path.resolve(process.argv[outIndex+1]):path.join(root,'build/presentation-v09-final');
await fs.mkdir(dir,{recursive:true});
const tableOwners=[9,16,21,22];
const chartSources=JSON.parse(await fs.readFile(path.join(root,'build/presentation-v09/chart-sources.json'),'utf8'));
const r=await finalizePresentation({workspaceDir:root,candidatePath:path.join(root,'build/presentation-v09/with-sources.pptx'),
 finalPath:path.join(dir,'slides.pptx'),pythonExecutable:python,
 integrityValidatorPath:path.join(skill,'container_tools/inspect_presentation_package_integrity.py'),
 layoutValidatorPath:path.join(skill,'container_tools/inspect_presentation_layout_geometry.py'),
 layoutArgs:['--expected-slide-size-emu','12192000,6858000','--validate-bullet-geometry',...tableOwners.flatMap(n=>['--require-native-table-slide',String(n)])],
 explicitTotalSlideCount:22,
 requiredNativeTableOwnerSlides:tableOwners,requiredNativeChartOwnerSlides:[3,8,10,11,17,18,19],
 fontPolicy:{basis:'design',families:['Arial']},materializeLiteralChartWorkbooks:true,chartSources,
 verifyArtifactToolImport:true,receiptPath:path.join(root,'build',path.basename(dir)+'-validation.json')});
console.log(JSON.stringify({finalPath:r.finalPath,receiptPath:r.receiptPath}));
