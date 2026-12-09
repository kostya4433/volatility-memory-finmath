"""Write the 10-minute talk from reviewed slide content. AI-assisted, 2026-12-09."""
import json
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
x = json.loads((ROOT / 'docs/presentation-content-v06.json').read_text())
assert len(x['slides']) == 19
assert sum(s['duration_seconds'] for s in x['slides']) == 600
lines = ['# Защита: память волатильности и дельта-хеджирование', '',
         '13 основных слайдов на 10 минут, 6 резервных для вопросов. Научные результаты v0.5 сохранены. Оформление v0.6 построено по двум пользовательским презентациям.', '',
         'Предлагаемый порядок выступления: Константин Гладченко — слайды 1–7, Артем Варламов — 8–13. Это распределение речи, а не утверждение о фактическом вкладе. Участники должны проверить и понимать материалы. Помощь ИИ от OpenAI раскрыта в SOURCE_NOTES.md.', '']
for i,s in enumerate(x['slides'],1):
    tag = f"{s['duration_seconds']} секунд" if s['kind']=='main' else 'резерв'
    lines.extend([f"## {i}. {s['title']} — {tag}", '', s['speaker_notes'], ''])
    if s.get('essential_caveat'):
        lines.extend(['Важно: '+s['essential_caveat'], ''])
lines.extend(['## Источники по слайдам',''])
for i,s in enumerate(x['slides'],1):
    refs=[]
    for key in s['source_ids']:
        src=x['sources'][key]
        refs.append(src.get('external_url') or src.get('path') or str(src))
    lines.append(f"{i}. "+'; '.join(refs))
(ROOT/'docs/defense-notes.md').write_text('\n'.join(lines)+'\n')
print('19 slides; 600 seconds; defense notes updated')
