"""Shared input validation and provenance helpers for preprocessing."""
import csv
import hashlib
import json
import re
from datetime import datetime, timezone
from pathlib import Path


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        while block := stream.read(1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def read_fasta(path):
    records, sid, parts = {}, None, []
    for line in Path(path).read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        if line.startswith('>'):
            if sid is not None:
                if not parts:
                    raise ValueError(f'Empty sequence: {sid}')
                records[sid] = ''.join(parts)
            sid, parts = line[1:].split()[0], []
            if sid in records:
                raise ValueError(f'Duplicate FASTA identifier: {sid}')
        elif sid is None:
            raise ValueError('Sequence before the first FASTA header.')
        else:
            parts.append(line)
    if sid is not None:
        if not parts:
            raise ValueError(f'Empty sequence: {sid}')
        records[sid] = ''.join(parts)
    if not records:
        raise ValueError('FASTA contains no sequences.')
    return records


def write_fasta(path, records):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(''.join(f'>{sid}\n{seq}\n' for sid, seq in records.items()))


def require_qualified_ids(ids):
    ids = list(ids)
    if len(ids) != len(set(ids)):
        raise ValueError('Duplicate sample identifiers.')
    for sid in ids:
        if '__' not in sid or not re.fullmatch(r'[A-Za-z0-9_.-]+', sid):
            raise ValueError(f'Expected a dataset-prefixed identifier, e.g. test1__P_seq_1: {sid}')


def read_mapping(path):
    with Path(path).open() as f:
        reader = csv.DictReader(f)
        if not {'seq_id', 'uniprot_acc'} <= set(reader.fieldnames or []):
            raise ValueError('Mapping CSV requires seq_id and uniprot_acc columns.')
        rows = list(reader)
    require_qualified_ids(row['seq_id'] for row in rows)
    return {row['seq_id']: row['uniprot_acc'].strip() for row in rows}


def write_features(path, ids, columns, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', newline='') as f:
        writer = csv.writer(f, lineterminator='\n')
        writer.writerow(['seq_id', *columns])
        writer.writerows([sid, *values] for sid, values in zip(ids, rows, strict=True))


def record_run(output, inputs, settings, **extra):
    output = Path(output)
    write_json(output.with_suffix(output.suffix + '.run.json'), {
        'created_at_utc': datetime.now(timezone.utc).isoformat(),
        'inputs': {str(p): sha256(p) for p in inputs},
        'settings': settings,
        'output_sha256': sha256(output),
        **extra,
    })
