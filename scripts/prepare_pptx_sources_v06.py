"""Add provenance outside native chart ranges. Does not change plotted values. AI-assisted."""
import io
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
from openpyxl import load_workbook
from openpyxl.styles import Font
import sys
p=Path(sys.argv[1]);out=Path(sys.argv[2])
sources={
 'package.xlsx':'FRED SP500, fixed project CSV. presentation/evidence.json: volatility_memory_illustration. Annualized sample SD (%), 10/120 completed prior returns, 2022; current return excluded.',
 'package2.xlsx':'results/calibration-ensemble-v05/analysis.json; baseline candidate 50; 40 fresh validation runs against 2017-2022 historical target. Annualized volatility (%).',
 'package3.xlsx':'results/calibration-ensemble-v05/analysis.json; baseline candidate 50; 40 fresh validation runs against 2017-2022 historical target. Excess kurtosis.',
 'package4.xlsx':'results/calibration-ensemble-v05/analysis.json; baseline candidate 50; 40 fresh validation runs against 2017-2022 historical target. Mean ACF of absolute returns, lags 1-5.'}
with ZipFile(p) as zin, ZipFile(out,'w',ZIP_DEFLATED) as zout:
 for item in zin.infolist():
  b=zin.read(item.filename)
  if item.filename.endswith('.xlsx'):
   w=load_workbook(io.BytesIO(b));sh=w.active;row=sh.max_row+2
   sh.cell(row,1,'Source');sh.cell(row,2,sources[Path(item.filename).name])
   for cells in sh:
    for c in cells:
     if c.value is not None:c.font=Font(name='Arial',size=11)
   sh.column_dimensions['A'].width=24;sh.column_dimensions['B'].width=30
   buf=io.BytesIO();w.save(buf);b=buf.getvalue()
  zout.writestr(item,b)
print(out)
