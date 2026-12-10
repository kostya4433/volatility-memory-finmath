"""Retain formula sources and editable chart evidence in the English deck."""
import io
import hashlib
import json
import posixpath
from pathlib import Path
import sys
from zipfile import ZipFile, ZIP_DEFLATED
from xml.etree import ElementTree as ET
from openpyxl import load_workbook
from openpyxl.styles import Font

SOURCE_BY_SLIDE = {
    3: 'FRED SP500 fixed project CSV; presentation/evidence.json, volatility_memory_illustration. Annualized SD (%), 10/120 completed prior returns, 2022. Current return excluded.',
    10: 'results/precision-v07/analysis.json, estimates.R1/S1. Annualized volatility difference in percentage points; two members of simultaneous family of five, 800 independent seed blocks.',
    11: 'results/adequacy-v07/analysis.json, model.baseline500.50.train.moments and empirical.train.moments. Model median and central 95% INDIVIDUAL model histories of 1509 returns, NOT confidence interval of mean; 500 histories. Historical FRED 2017-2022. Volatility multiplied by100; kurtosis/ACF unchanged.',
    14: 'results/extension-v04/analysis.json, simultaneous_exposure_intervals. Window volatility difference in percentage points at five exposure multipliers. Joint95% intervals; endpoints drawn as separate series.',
    16: 'results/precision-v07/analysis.json, estimates.S0/S1/R0/R1/I. All five simultaneous95% intervals in percentage points, 800 seed blocks, 50000 centered studentized block bootstrap draws.',
    17: 'results/timing-v07/analysis.json, estimates.T_own/T_donor/T_interaction. Start minus post_background window differences in percentage points; separate simultaneous family3, 400 blocks, 50000 draws.',
    18: 'results/horizons-v07/analysis.json, estimates. Nonoverlapping1/5/21-day aggregated log returns, annualized SD with sqrt(252/h), paired window differences in percentage points. Joint family3, descriptive reuse of500 old pairs; not new independent H1.',
}
NS = {'r': 'http://schemas.openxmlformats.org/package/2006/relationships'}


def main():
    source, target, manifest = map(Path, sys.argv[1:4])
    chart_sources = {}
    workbook_sources = {}
    math_dir = Path(__file__).resolve().parents[1] / 'presentation/math-v08'
    formulas = json.loads((math_dir / 'sources.json').read_text())
    formula_hashes = {hashlib.sha256((math_dir / (name+'.png')).read_bytes()).hexdigest(): name
                      for name in formulas}
    pn = 'http://schemas.openxmlformats.org/presentationml/2006/main'
    an = 'http://schemas.openxmlformats.org/drawingml/2006/main'
    rn = 'http://schemas.openxmlformats.org/officeDocument/2006/relationships'
    ET.register_namespace('p', pn); ET.register_namespace('a', an); ET.register_namespace('r', rn)
    with ZipFile(source) as zin:
        for slide, note in SOURCE_BY_SLIDE.items():
            relpath = f'ppt/slides/_rels/slide{slide}.xml.rels'
            root = ET.fromstring(zin.read(relpath))
            for rel in root:
                if rel.attrib.get('Type', '').endswith('/chart'):
                    chart = posixpath.normpath(posixpath.join('ppt/slides', rel.attrib['Target'])).lstrip('/')
                    chart_sources[chart] = note
                    crel = posixpath.join(posixpath.dirname(chart), '_rels', posixpath.basename(chart)+'.rels')
                    if crel in zin.namelist():
                        for item in ET.fromstring(zin.read(crel)):
                            if item.attrib.get('Type', '').endswith('/package'):
                                workbook = posixpath.normpath(posixpath.join(posixpath.dirname(chart), item.attrib['Target'])).lstrip('/')
                                workbook_sources[workbook] = note
                                chart_sources.pop(chart, None)
        with ZipFile(target, 'w', ZIP_DEFLATED) as zout:
            for item in zin.infolist():
                data = zin.read(item.filename)
                if item.filename.startswith('ppt/slides/slide') and item.filename.endswith('.xml'):
                    tree = ET.fromstring(data)
                    rel_path = posixpath.join(posixpath.dirname(item.filename), '_rels', posixpath.basename(item.filename)+'.rels')
                    links = {r.attrib['Id']: posixpath.normpath(posixpath.join(posixpath.dirname(item.filename), r.attrib['Target'])).lstrip('/')
                             for r in ET.fromstring(zin.read(rel_path))}
                    changed = False
                    for picture in tree.findall('.//{'+pn+'}pic'):
                        blip = picture.find('.//{'+an+'}blip')
                        if blip is None: continue
                        target = links.get(blip.attrib.get('{'+rn+'}embed'))
                        if target not in zin.namelist(): continue
                        formula = formula_hashes.get(hashlib.sha256(zin.read(target)).hexdigest())
                        if formula:
                            props = picture.find('.//{'+pn+'}cNvPr')
                            props.set('name', 'Formula '+formula)
                            props.set('descr', formulas[formula]['latex'])
                            changed = True
                    if changed: data = ET.tostring(tree, encoding='utf-8', xml_declaration=True)
                if item.filename in workbook_sources:
                    w = load_workbook(io.BytesIO(data)); sh = w.active
                    sh.cell(sh.max_row+2, 1, 'Source')
                    sh.cell(sh.max_row, 2, workbook_sources[item.filename])
                    for row in sh:
                        for cell in row:
                            if cell.value is not None: cell.font = Font(name='Arial', size=11)
                    sh.column_dimensions['A'].width = 28
                    sh.column_dimensions['B'].width = 38
                    buf = io.BytesIO(); w.save(buf); data = buf.getvalue()
                # Set document proofing language without changing visible text.
                if item.filename.startswith('ppt/') and item.filename.endswith('.xml'):
                    tree = ET.fromstring(data)
                    changed = False
                    for local in ('rPr', 'defRPr', 'endParaRPr'):
                        for props in tree.iter('{'+an+'}'+local):
                            props.set('lang', 'en-US')
                            changed = True
                    if changed:
                        data = ET.tostring(tree, encoding='utf-8', xml_declaration=True)
                zout.writestr(item, data)
    manifest.write_text(json.dumps(chart_sources, ensure_ascii=False, indent=2)+'\n')
    print(json.dumps({'charts': len(chart_sources), 'existing_workbooks': len(workbook_sources)}))


if __name__ == '__main__':
    main()
