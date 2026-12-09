"""Strict historical-source verification for the documented v0.7 dtype fix.

This module performs no simulation or inference. Historical records continue
binding the original bytes. A current file is accepted in their place only if
it is exactly those bytes plus the single explicitly declared dtype edit.
AI-assisted implementation, OpenAI tools.
"""
from pathlib import Path
import hashlib
import json

OLD = b'strikes = np.full(nh, cfg.initial_price)'
NEW = b'strikes = np.full(nh, cfg.initial_price, dtype=float)'
ALLOWED = {'src/volmemory/market.py', 'src/volmemory/experimental_v05.py'}


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def historical_source_provenance(root, relative):
    root = Path(root).resolve()
    relative = str(relative)
    path = root / relative
    current = path.read_bytes()
    current_hash = digest(current)
    record_path = root / 'research/dtype-fix-v07.json'
    if relative not in ALLOWED or not record_path.exists():
        return {'mode': 'unchanged', 'historical_sha256': current_hash,
                'current_sha256': current_hash}
    record = json.loads(record_path.read_text())
    entry = record['sources'].get(relative)
    if entry is None:
        raise ValueError('Declared dtype migration omits source: ' + relative)
    archived_path = (root / entry['archived_file']).resolve()
    expected_archive = root / 'research/archive/v0.5.1/frozen-engine' / Path(relative).name
    if archived_path != expected_archive:
        raise ValueError('Unexpected dtype archive location: ' + relative)
    original = archived_path.read_bytes()
    if digest(original) != entry['before_sha256']:
        raise ValueError('Historical engine archive hash mismatch: ' + relative)
    if current_hash != entry['after_sha256']:
        raise ValueError('Current dtype-corrected engine hash mismatch: ' + relative)
    if original.count(OLD) != 1 or original.replace(OLD, NEW) != current:
        raise ValueError('Engine changed beyond the single authorized dtype edit: ' + relative)
    if not record.get('float_baseline_bitwise_verified'):
        raise ValueError('Missing recorded float-baseline compatibility verification')
    return {'mode': 'declared_single_dtype_fix', 'historical_sha256': digest(original),
            'current_sha256': current_hash, 'archive': entry['archived_file'],
            'record': 'research/dtype-fix-v07.json'}


def historical_source_hash(root, relative):
    return historical_source_provenance(root, relative)['historical_sha256']
