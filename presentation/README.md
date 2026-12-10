# English presentation v0.8

The main talk contains **13 slides / 600 seconds**, followed by **9 backup slides**. All slide text, charts, tables and speaker notes are in English. Use the [English speaker script](../docs/defense-guide-v08-en.md) for rehearsal and the [Russian explanation sheet](../docs/defense-cheatsheet-v08-ru.md) to understand the mechanism and formulas. The script starts with a simple hedge example and window comparison, then explains the paired experiment, findings and limits. Formal contrasts remain in the backup slides.

Final files: [PowerPoint](../deliverables/slides.pptx) and [PDF](../deliverables/slides.pdf), exported from the final PPTX through Microsoft PowerPoint. There are nine editable charts with embedded Excel data and four native tables. The previous Russian deck and documentation are preserved in `deliverables/archive/v0.7/` and `docs/archive/v0.7/`.

## Evidence and formulas

This release changes presentation and explanation only. It introduces **no market simulations, calibration changes or statistical tests**. [evidence-v07.json](evidence-v07.json), the scientific results and the 17-page Russian report remain unchanged. The primary graph shows two members of the original simultaneous family of five; their intervals are not recalculated for the displayed subset. Model adequacy ranges describe individual simulated histories, not confidence intervals for their mean.

The 17 equation placements come from explicit LaTeX rendered through Matplotlib mathtext/STIX. Sources, transparent PNGs and SVGs are in [math-v08](math-v08/); LaTeX is also stored in image alternative text. Two illustrated equations use decimal points instead of commas; all other equation assets are unchanged from v0.7. These are equation images, not native PowerPoint Equation objects. The report is typeset directly in LaTeX and remains available as [PDF](../deliverables/report.pdf) with [TeX source](../docs/report-v07.tex).

## Reproduction

The build uses Node with `@oai/artifact-tool`, Python with Matplotlib and openpyxl, and the Presentations verification package from OpenAI runtime 26.1207.11428. Environment variables `ARTIFACT_TOOL_MODULE`, `PRESENTATIONS_SKILL_DIR`, `PRESENTATION_PYTHON` and `RUNTIME_NODE_MODULES` can specify those installations. The finalizer uses the fixed intermediate directory `build/presentation-v08`; select a fresh final output directory.

From the project root, using the checked-in evidence:

```bash
python scripts/prepare_presentation_v08.py
python scripts/render_math_v08.py
node scripts/build_presentation_v08.mjs --render
python scripts/prepare_pptx_sources_v08.py \
  build/presentation-v08/slides.pptx \
  build/presentation-v08/with-sources.pptx \
  build/presentation-v08/chart-sources.json
node scripts/finalize_presentation_v08.mjs --out build/presentation-v08-final-new
python scripts/audit_presentation_v08.py \
  --pptx build/presentation-v08-final-new/slides.pptx \
  --out /tmp/presentation-v08-audit.json
```

The English text and notes are generated from `scripts/prepare_presentation_v08.py`; translations of native objects are in `presentation/english-v08.mjs`. The unchanged v0.7 builders provide the geometry and scientific content. Do not edit only generated JSON if an edit must survive regeneration. `presentation/live-v08.mjs` updates the existing native presentation in place while preserving slide IDs.

## Verification

The portable check requires neither Artifact Tool nor PowerPoint, FRED CSV or NPZ paths:

```bash
python -m unittest discover -s tests -v
python scripts/audit_precision_research_v07.py --out /tmp/research-v07-check.json
python scripts/audit_presentation_v08.py \
  --pptx deliverables/slides.pptx --out /tmp/presentation-v08-check.json
```

Without `--pptx`, the last command checks source evidence, language, scope notes and formulas only. With it, it also compares all chart values, axes and embedded workbooks to the archived v0.7 deck. The full suite passes **203 tests**; the final presentation passes **2160 checks**, including 1667 numeric comparisons. Native series are exactly preserved; the largest difference in independently recomputed source arithmetic is 1.07 × 10⁻¹⁴. These are computational checks, not independent human validation of the research.

The final PDF is exported with PowerPoint's **Optimize for print** option and all 22 pages are visually inspected. Native rendering is checked separately from OOXML arithmetic because other exporters have previously lost interval lines. All 22 live slides render and match the local approved previews pixel for pixel. Receipts are `results/verification/presentation-data-v08.json`, `slides-v08-qa.json` and `live-slides-v08-qa.json`.

PowerPoint for Mac may render native chart axis decimals using the computer’s regional separator. In this PDF, some axes use commas while nearby estimates use points; the numeric values and scales are unchanged. This display detail is recorded in the native PDF QA receipt.

## Design and assistance

The supplied `Group17_Crypto_Liquidity_Presentation.pptx` and `Corwin_Schultz_HL_Spread.pptx` informed the design. The latter supplied palette and logos. Other authors, group numbers and scientific content were not copied; the reference decks are not redistributed in Git.

OpenAI tools assisted with research, editing, assembly and checks, as disclosed in `SOURCE_NOTES.md`. The speaker script supports rehearsal and does not attest to personal work completed by the named participants.
