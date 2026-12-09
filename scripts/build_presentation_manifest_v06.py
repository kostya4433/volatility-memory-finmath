#!/usr/bin/env python3
"""Build release 0.5.1 for presentation design 0.6 over frozen research 0.5.

Every old source/artifact hash is verified before an output is written. Only
the explicit presentation/documentation allowlist may change. Research runs,
unit-test records, empirical limitations and scientific audit metadata are
inherited verbatim from the archived v0.5 manifest. No market run is launched.

Original AI-assisted implementation, OpenAI tools. Run only after final PPTX,
PDF, presentation audit and visual/package QA receipts have been materialized.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = 'research/archive/v0.5/release_manifest.json'
ALLOW_CHANGED_OLD = frozenset({
    '.github/workflows/tests.yml', 'README.md', 'STATUS.md', 'docs/defense-notes.md',
    'deliverables/slides.pdf', '.gitignore',
})
DATA_AUDIT = 'results/verification/presentation-data-v06.json'
VISUAL_QA = 'results/verification/slides-v06-qa.json'
PACKAGE_QA = 'results/verification/presentation-package-v06.json'
LIVE_PAGE_ID = 'page_a32e76377c88819189153fb09ceafedc'


def read_json(path):
    return json.loads(Path(path).read_text())


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def local_file(root, relative):
    relative = Path(relative)
    if relative.is_absolute() or '..' in relative.parts:
        raise ValueError('Manifest entry must be a safe project-relative file: ' + str(relative))
    path = (root / relative).resolve()
    if not path.is_relative_to(root) or not path.is_file():
        raise ValueError('Required release file is missing or outside the project: ' + str(relative))
    return path


def verify_old_hashes(root, previous):
    """Preserve all old entries, including the same path in both hash maps."""
    hashes, updates, mismatches = {}, {}, []
    entries, prior_by_path = 0, {}
    for section in ('source_sha256', 'artifact_sha256'):
        for relative, expected in previous[section].items():
            entries += 1
            if relative in prior_by_path and prior_by_path[relative] != expected:
                raise ValueError('Archived manifest disagrees with itself for ' + relative)
            prior_by_path[relative] = expected
            if relative not in hashes:
                hashes[relative] = sha256(local_file(root, relative))
            current = hashes[relative]
            if current != expected:
                if relative not in ALLOW_CHANGED_OLD:
                    mismatches.append(relative)
                else:
                    updates[relative] = {'prior_sha256': expected, 'current_sha256': current}
    if mismatches:
        raise ValueError('Science/source preservation failed outside the presentation allowlist: '
                         + ', '.join(sorted(set(mismatches))))
    for relative, expected in previous['frozen_engine_sha256'].items():
        if sha256(local_file(root, relative)) != expected:
            raise ValueError('Frozen market engine changed: ' + relative)
    report = 'deliverables/report.pdf'
    if sha256(local_file(root, report)) != previous['artifact_sha256'][report]:
        raise ValueError('The scientific report PDF changed')
    # Archive copies must genuinely preserve the former delivered presentation
    # and defense notes, rather than merely existing under an archive path.
    copies = {
        'deliverables/archive/v0.5/slides.pdf': previous['artifact_sha256']['deliverables/slides.pdf'],
        'docs/archive/defense-notes-v05.md': previous['source_sha256']['docs/defense-notes.md'],
    }
    for relative, expected in copies.items():
        if sha256(local_file(root, relative)) != expected:
            raise ValueError('Archived previous presentation file differs: ' + relative)
    return hashes, {'old_hash_entries_verified': entries, 'old_distinct_files_verified': len(hashes),
                    'allowed_changed_files': updates, 'archive_copies_verified': copies,
                    'unchanged_report_sha256': previous['artifact_sha256'][report],
                    'frozen_engine_unchanged': True, 'unexpected_scientific_changes': []}


def verify_input_bindings(root, receipt, required, label):
    bindings = receipt.get('input_sha256', {})
    for relative in required:
        if relative not in bindings:
            raise ValueError(label + ' does not bind required input: ' + relative)
    for relative, expected in bindings.items():
        if sha256(local_file(root, relative)) != expected:
            raise ValueError(label + ' is stale for input: ' + relative)


def verify_presentation_qa(root):
    data = read_json(local_file(root, DATA_AUDIT))
    visual = read_json(local_file(root, VISUAL_QA))
    package = read_json(local_file(root, PACKAGE_QA))
    if data.get('passed') is not True or data.get('failed_checks'):
        raise ValueError('Presentation data audit has not passed')
    if data.get('counts') != {'slides': 19, 'notes': 19, 'charts': 6, 'tables': 5, 'embedded_workbooks': 6}:
        raise ValueError('Presentation data audit has unexpected final package counts')
    verify_input_bindings(root, data, ['deliverables/slides.pptx', 'presentation/evidence.json',
                                    'deliverables/report.pdf', ARCHIVE], 'Presentation data audit')
    if visual.get('passed') is not True:
        raise ValueError('Final visual/native-application QA has not passed')
    verify_input_bindings(root, visual, ['deliverables/slides.pptx', 'deliverables/slides.pdf',
                                      'deliverables/report.pdf'], 'Final presentation QA')
    pptx_hash = sha256(local_file(root, 'deliverables/slides.pptx'))
    if package.get('finalSha256') != pptx_hash:
        raise ValueError('Package-validation receipt does not match final PPTX')
    integrity = package.get('packageIntegrity', {})
    layout = package.get('presentationLayout', {})
    imported = package.get('firstPartyImport', {})
    quantitative = package.get('nativeQuantitativeCharts', {}).get('report', {})
    if integrity.get('status') != 'pass' or integrity.get('finding_count') != 0:
        raise ValueError('Final package integrity failed')
    if layout.get('finding_count') != 0:
        raise ValueError('Final package has unresolved layout findings')
    if imported.get('passed') is not True or imported.get('sha256') != pptx_hash:
        raise ValueError('First-party import receipt does not match final PPTX')
    if quantitative.get('passed') is not True:
        raise ValueError('Native quantitative chart validation failed')
    # Warnings are preserved, not silently equated with zero findings or
    # cleared by this builder. Their visual resolution belongs to the QA file.
    return {
        'data_audit': {'file': DATA_AUDIT, 'passed': True, 'checks': data['check_count'],
                       'numeric_comparisons': data['numeric_comparisons'],
                       'maximum_absolute_numeric_error': data['maximum_absolute_numeric_error'],
                       'counts': data['counts']},
        'visual_native_qa': {'file': VISUAL_QA, 'passed': True},
        'package_qa': {'file': PACKAGE_QA, 'integrity_status': integrity['status'],
                       'layout_finding_count': layout['finding_count'],
                       'layout_warning_count': layout.get('warning_count', len(layout.get('warnings', []))),
                       'layout_warnings': layout.get('warnings', []),
                       'first_party_import_passed': True, 'native_quantitative_charts_passed': True},
    }


def build(root, live_page_id=LIVE_PAGE_ID):
    root = Path(root).resolve()
    previous = read_json(local_file(root, ARCHIVE))
    if previous.get('release') != '0.5.0':
        raise ValueError('Expected the immutable archived scientific release 0.5.0')
    current_hashes, preservation = verify_old_hashes(root, previous)
    qa = verify_presentation_qa(root)
    required_sources = {
        '.gitignore',
        'presentation/evidence.json', 'presentation/deck.mjs', 'presentation/backup.mjs',
        'docs/presentation-content-v06.json', 'docs/archive/defense-notes-v05.md',
        'scripts/build_presentation_manifest_v06.py',
    }
    required_sources.update(str(path.relative_to(root)) for path in (root / 'presentation').rglob('*') if path.is_file())
    for pattern in ('*_v06.py', '*_v06.mjs'):
        required_sources.update(str(path.relative_to(root)) for path in (root / 'scripts').glob(pattern) if path.is_file())
    required_artifacts = {
        'deliverables/archive/v0.5/slides.pdf', 'deliverables/slides.pptx', 'deliverables/slides.pdf',
        'docs/archive/defense-notes-v05.md', 'docs/presentation-content-v06.json',
        'presentation/evidence.json', ARCHIVE, DATA_AUDIT, VISUAL_QA, PACKAGE_QA,
    }
    source_hashes = {relative: current_hashes[relative] for relative in previous['source_sha256']}
    artifact_hashes = {relative: current_hashes[relative] for relative in previous['artifact_sha256']}
    for relative in sorted(required_sources):
        source_hashes[relative] = sha256(local_file(root, relative))
    for relative in sorted(required_artifacts):
        artifact_hashes[relative] = sha256(local_file(root, relative))
    for relative in source_hashes.keys() & artifact_hashes.keys():
        if source_hashes[relative] != artifact_hashes[relative]:
            raise ValueError('Inconsistent release hash maps: ' + relative)
    result = copy.deepcopy(previous)
    result.update(
        release='0.5.1', research_version='0.5', presentation_design_version='0.6',
        stage='presentation_only_release_over_frozen_research_v05', presentation_only=True,
        new_market_runs_in_this_release=0, new_hypothesis_tests_in_this_release=0,
        prior_release_manifest=ARCHIVE,
        scientific_recorded_date=previous.get('recorded_date'),
        scientific_metadata_scope='Research run counts, original unit-test record, scientific limitations, author/approval references and research audit are inherited unchanged from release 0.5.0. Historical new_runs describes the v0.5 research increment, not this presentation-only release.',
        scientific_preservation=preservation, presentation_verification=qa,
        source_sha256=dict(sorted(source_hashes.items())), artifact_sha256=dict(sorted(artifact_hashes.items())),
        presentation_assets={
            'editable_deck': 'deliverables/slides.pptx', 'native_pdf': 'deliverables/slides.pdf',
            'full_precision_evidence': 'presentation/evidence.json', 'defense_notes': 'docs/defense-notes.md',
            'previous_slides': 'deliverables/archive/v0.5/slides.pdf',
            'previous_defense_notes': 'docs/archive/defense-notes-v05.md',
            'original_research_report': 'deliverables/report.pdf',
        },
    )
    if live_page_id:
        result['presentation_assets']['live_page_id'] = live_page_id
    # Defensive invariant: updating packaging metadata must not rewrite any
    # scientific metadata carried by the archived release.
    scientific_fields = ['authors', 'teacher_approval_reference', 'preserved_runs', 'new_runs', 'unit_tests',
                         'independent_audit_file', 'frozen_engine_sha256', 'source_data_sha256',
                         'scientific_limits', 'human_tasks_remaining', 'mechanism_protocol_commit',
                         'calibration_protocol_commit', 'mechanism_implementation_commit', 'calibration_implementation_commit']
    for key in scientific_fields:
        if result.get(key) != previous.get(key):
            raise AssertionError('Inherited scientific metadata changed: ' + key)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project', type=Path, default=ROOT)
    parser.add_argument('--out', type=Path)
    parser.add_argument('--live-page-id', default=LIVE_PAGE_ID,
                        help='Optional live-page identifier; pass an empty string to omit it.')
    args = parser.parse_args(argv)
    root = args.project.resolve()
    output = args.out.resolve() if args.out else root / 'release_manifest.json'
    try:
        if output == (root / ARCHIVE).resolve() or (root / 'research/archive').resolve() in output.parents:
            raise ValueError('The archived scientific release cannot be overwritten')
        manifest = build(root, live_page_id=args.live_page_id)
        output.parent.mkdir(parents=True, exist_ok=True)
        temporary = output.with_name(output.name + '.tmp')
        temporary.write_text(json.dumps(manifest, indent=2, ensure_ascii=False, allow_nan=False) + '\n')
        os.replace(temporary, output)
    except (ValueError, KeyError, OSError, AssertionError) as error:
        print('Presentation release blocked: ' + str(error), file=sys.stderr)
        return 2
    print(json.dumps({'release': manifest['release'], 'presentation_only': True,
                      'new_market_runs': 0, 'old_hash_entries_verified': manifest['scientific_preservation']['old_hash_entries_verified'],
                      'allowed_changed_files': sorted(manifest['scientific_preservation']['allowed_changed_files']),
                      'source_entries': len(manifest['source_sha256']), 'artifact_entries': len(manifest['artifact_sha256']),
                      'output': str(output)}, ensure_ascii=False))
    return 0


if __name__ == '__main__':
    sys.exit(main())
