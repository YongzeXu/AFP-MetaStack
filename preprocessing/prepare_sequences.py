#!/usr/bin/env python3
"""Convert one dataset CSV to a FASTA with dataset-qualified sample IDs."""
import argparse
import csv
from pathlib import Path

from common import record_run, require_qualified_ids, write_fasta


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input-csv', type=Path, required=True)
    parser.add_argument('--split', required=True, choices=['train', 'test1', 'test2'])
    parser.add_argument('--out-fasta', type=Path, required=True)
    args = parser.parse_args()
    with args.input_csv.open() as f:
        reader = csv.DictReader(f)
        if not {'seq_id', 'sequence', 'label'} <= set(reader.fieldnames or []):
            raise ValueError('Dataset CSV requires seq_id, sequence, and label.')
        rows = list(reader)
    ids = [f"{args.split}__{row['seq_id']}" for row in rows]
    require_qualified_ids(ids)
    sequences = {}
    for sid, row in zip(ids, rows):
        seq = row['sequence'].strip().upper()
        if not seq or not seq.isalpha() or not seq.isascii():
            raise ValueError(f'Invalid amino-acid sequence: {sid}')
        if row['label'] not in ['0', '1']:
            raise ValueError(f'Expected binary label: {sid}')
        sequences[sid] = seq
    write_fasta(args.out_fasta, sequences)
    record_run(args.out_fasta, [args.input_csv], {'split': args.split, 'rows': len(rows)})
    print(f'Wrote {len(rows)} sequences to {args.out_fasta}')


if __name__ == '__main__':
    main()
