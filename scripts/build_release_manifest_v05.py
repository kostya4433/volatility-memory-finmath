"""Bind the completed v0.5 release to its source and evidence files.

Original AI-assisted implementation, OpenAI tools, 2026-12-09.
This command performs no simulation and changes no scientific results.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def load(name):
    return json.loads((ROOT / name).read_text())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    prior = load('research/archive/v0.4/release_manifest.json')
    tests = load('results/verification/tests-v05.json')
    audit = load('results/verification/research-v05-audit.json')
    mechanism = load('results/mechanism-v05/analysis.json')
    calibration = load('results/calibration-ensemble-v05/analysis.json')
    if not tests['passed'] or not audit['passed']:
        raise ValueError('Successful final tests and independent audit are required')
    if mechanism['planned_runs'] != 2400 or mechanism['failed_runs'] != 0:
        raise ValueError('Mechanism experiment is not complete')
    if calibration['recorded_runs'] != 1600 or calibration['status'] != 'complete':
        raise ValueError('Calibration audit is not complete')
    if mechanism['path_audit']['paths_checked'] != 2400:
        raise ValueError('Full mechanism path verification is required')
    if calibration['technical']['saved_paths_reopened'] != 1600:
        raise ValueError('Full calibration path verification is required')
    frozen = {}
    for name in ('config', 'market', 'black_scholes', 'metrics'):
        path = f'src/volmemory/{name}.py'
        frozen[path] = digest(ROOT / path)
        if frozen[path] != prior['source_sha256'][path]:
            raise ValueError(f'Original engine changed: {path}')
    mechanism_spec = load('results/mechanism-v05/manifest.json')['specification']
    for name, value in mechanism_spec['engine_files_sha256'].items():
        if digest(ROOT / name) != value:
            raise ValueError(f'Mechanism source changed after calculation: {name}')
    for folder, runner in (('mechanism-v05', 'run_mechanism_v05.py'),
                           ('calibration-ensemble-v05', 'calibration_ensemble_v05.py')):
        spec = load(f'results/{folder}/manifest.json')['specification']
        if digest(ROOT / 'scripts' / runner) != spec['runner_sha256']:
            raise ValueError(f'Runner changed after calculation: {runner}')
        protocol = ('mechanism-protocol-v05.md' if folder == 'mechanism-v05'
                    else 'calibration-protocol-v05.md')
        if digest(ROOT / 'research' / protocol) != spec['protocol_sha256']:
            raise ValueError(f'Protocol changed after calculation: {protocol}')
        design = ('mechanism_v05.json' if folder == 'mechanism-v05'
                  else 'calibration_ensemble_v05.json')
        design_hash = digest(ROOT / 'configs' / design)
        if folder == 'mechanism-v05':
            encoded = json.dumps(load('configs/' + design), sort_keys=True,
                                 separators=(',', ':'), ensure_ascii=False,
                                 allow_nan=False).encode()
            design_hash = hashlib.sha256(encoded).hexdigest()
        if design_hash != spec['design_sha256']:
            raise ValueError(f'Design changed after calculation: {design}')
    if digest(ROOT / 'scripts/analyze_mechanism_v05.py') != mechanism['analysis_script_sha256']:
        raise ValueError('Mechanism analysis implementation changed after calculation')
    source_files = set(prior['source_sha256'])
    for folder, pattern in (('src', '*.py'), ('tests', '*.py'), ('scripts', '*.py'),
                            ('configs', '*.json'), ('research', '*v05.md'),
                            ('research_notes', '*.md'), ('reports', '*.md')):
        source_files.update(str(p.relative_to(ROOT)) for p in (ROOT / folder).rglob(pattern))
    source_files.update(('README.md', 'STATUS.md', 'SOURCE_NOTES.md',
                         'pyproject.toml', '.github/workflows/tests.yml',
                         'docs/report.md', 'docs/defense-notes.md', 'docs/research-results-v05.md'))
    artifacts = set(prior['artifact_sha256'])
    for folder in ('mechanism-v05', 'calibration-ensemble-v05'):
        artifacts.update(str(p.relative_to(ROOT)) for p in (ROOT / 'results' / folder).iterdir()
                         if p.is_file() and p.suffix in ('.json', '.csv', '.md', '.txt', '.png', '.pdf'))
    artifacts.update(('results/verification/tests-v05.json', 'results/verification/tests-v05.txt',
                      'results/verification/research-v05-audit.json',
                      'results/verification/report-v05-qa.json',
                      'results/verification/slides-v05-qa.json',
                      'results/verification/reproduction-v05-qa.json',
                      'deliverables/report.pdf', 'deliverables/slides.pdf',
                      'deliverables/contributions-to-sign.pdf',
                      'deliverables/archive/v0.4/report.pdf', 'deliverables/archive/v0.4/slides.pdf',
                      'research/archive/v0.4/release_manifest.json'))
    release = {
        'release': '0.5.0', 'recorded_date': '2026-12-09',
        'stage': 'completed_mechanism_and_calibration_audit_with_empirical_limitations',
        'authors': prior['authors'], 'repository': prior['repository'], 'repository_private': True,
        'teacher_approval_reference': prior['teacher_approval_reference'],
        'prior_release_manifest': 'research/archive/v0.4/release_manifest.json',
        'mechanism_protocol_commit': 'e7d6f35', 'calibration_protocol_commit': '790aa8c',
        'mechanism_implementation_commit': '2678193', 'calibration_implementation_commit': '8e1e5a1',
        'preserved_runs': {'original': 650, 'followup_v04': 10560},
        'new_runs': {'mechanism': 2400, 'calibration_comparison': 1600},
        'unit_tests': tests, 'independent_audit_file': 'results/verification/research-v05-audit.json',
        'frozen_engine_sha256': frozen,
        'source_data_sha256': prior['source_data_sha256'],
        'source_sha256': {name: digest(ROOT / name) for name in sorted(source_files)},
        'artifact_sha256': {name: digest(ROOT / name) for name in sorted(artifacts)},
        'unpublished_local_data': 'Raw FRED CSV and NPZ paths are local; each saved path hash is in its runs.csv.',
        'scientific_limits': [
            'Finite estimation windows, not a mathematical long-memory process.',
            'Intervention effects are conditional on this donor construction and market specification.',
            'C_sigma and interaction intervals including zero do not establish equivalence.',
            'No candidate among the ten fixed configurations passed the additional empirical compatibility filter.',
            'The filter is a declared follow-up engineering choice, not a parameter confidence region or course requirement.',
            'Intraday timing, capital limits, order-book liquidity and empirical option exposures were not validated.'
        ],
        'human_tasks_remaining': ['Grant instructor repository access', 'Review and sign actual contributions',
                                 'Understand and rehearse the defense']
    }
    (ROOT / 'release_manifest.json').write_text(json.dumps(release, indent=2, ensure_ascii=False) + '\n')
    print(f"Release 0.5.0: {len(source_files)} source hashes, {len(artifacts)} artifact hashes")


if __name__ == '__main__':
    main()
