# Prepared with OpenAI tools, 2026-12-10; assistance disclosed in SOURCE_NOTES.md.
"""Package the same scientific workbooks/formulas after the v0.9 slide reorder."""
import json
from pathlib import Path
import prepare_pptx_sources_v08 as previous

if __name__ == '__main__':
    root = Path(__file__).resolve().parents[1]
    content = json.loads((root / 'docs/presentation-content-v09-en.json').read_text())
    old_to_new = {s['old_source_number']: s['number'] for s in content['slides']}
    if sorted(old_to_new) != list(range(1, 23)):
        raise ValueError('Every original slide must be retained exactly once')
    previous.SOURCE_BY_SLIDE = {old_to_new[n]: text for n, text in previous.SOURCE_BY_SLIDE.items()}
    previous.main()
