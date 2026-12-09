#!/usr/bin/env python3
"""Select the highest-bit-score UniProt BLAST hit for each query, retaining no-hit rows."""
import argparse
import csv
import subprocess
from pathlib import Path

from common import read_fasta, record_run, require_qualified_ids


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--query-fasta', type=Path, required=True)
    parser.add_argument('--blast-tsv', type=Path, required=True, help='BLAST outfmt 6 (the standard 12 columns).')
    parser.add_argument('--blast-db', help='Run blastp first against this local database; otherwise parse --blast-tsv.')
    parser.add_argument('--blastp', default='blastp')
    parser.add_argument('--threads', type=int, default=8)
    parser.add_argument('--out-csv', type=Path, required=True)
    args = parser.parse_args()
    queries = read_fasta(args.query_fasta)
    require_qualified_ids(queries)
    command = None
    if args.blast_db:
        args.blast_tsv.parent.mkdir(parents=True, exist_ok=True)
        command = [args.blastp, '-query', str(args.query_fasta), '-db', args.blast_db,
                   '-outfmt', '6', '-max_target_seqs', '1', '-num_threads', str(args.threads),
                   '-out', str(args.blast_tsv)]
        subprocess.run(command, check=True)
    hits = {}
    for line in args.blast_tsv.read_text().splitlines():
        if not line.strip():
            continue
        fields = line.split('\t')
        if len(fields) < 12:
            raise ValueError('Expected the standard 12-column BLAST outfmt 6.')
        sid = fields[0]
        if sid not in queries:
            raise ValueError(f'BLAST query absent from the input FASTA: {sid}')
        score = float(fields[11])
        if sid not in hits or score > float(hits[sid][11]):
            hits[sid] = fields
    args.out_csv.parent.mkdir(parents=True, exist_ok=True)
    with args.out_csv.open('w', newline='') as f:
        writer = csv.writer(f, lineterminator='\n')
        writer.writerow(['seq_id', 'uniprot_acc', 'sseqid_raw', 'pident', 'evalue', 'bitscore', 'blast_mapped'])
        for sid in queries:
            if sid not in hits:
                writer.writerow([sid, '', '', '', '', '', 0])
                continue
            row = hits[sid]
            parts = row[1].split('|')
            accession = parts[1] if len(parts) >= 3 and parts[0] in {'sp', 'tr'} else row[1]
            writer.writerow([sid, accession, row[1], row[2], row[10], row[11], 1])
    record_run(args.out_csv, [args.query_fasta, args.blast_tsv],
               {'selection': 'highest bitscore', 'command': command, 'blast_database': args.blast_db})
    print(f'Wrote {len(queries)} rows, {len(hits)} with hits.')


if __name__ == '__main__':
    main()
