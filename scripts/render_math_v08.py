"""Localize two decimal separators, preserving all other verified formula assets."""
import json
import shutil
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]


def main():
    original = ROOT / 'presentation/math-v07'
    output = ROOT / 'presentation/math-v08'
    output.mkdir(parents=True, exist_ok=True)
    records = json.loads((original / 'sources.json').read_text())
    for source in original.glob('*'):
        if source.is_file():
            shutil.copyfile(source, output / source.name)
    plt.rcParams.update({'mathtext.fontset': 'stix', 'svg.fonttype': 'path',
                         'svg.hashsalt': 'volmemory-english-v08'})
    for name in ('delta_before', 'delta_after'):
        record = records[name]
        record['latex'] = record['latex'].replace('0{,}', '0.')
        fig = plt.figure(figsize=(12, 1.8))
        fig.text(.01, .5, '$' + record['latex'] + '$', fontsize=40,
                 color=record['color'], va='center', ha='left')
        for extension in ('svg', 'png'):
            fig.savefig(output / (name + '.' + extension), transparent=True,
                        bbox_inches='tight', pad_inches=.025, dpi=240,
                        metadata={'Date': None} if extension == 'svg' else {})
        plt.close(fig)
    (output / 'sources.json').write_text(json.dumps(records, ensure_ascii=False,
                                                   indent=2) + '\n')


if __name__ == '__main__':
    main()
