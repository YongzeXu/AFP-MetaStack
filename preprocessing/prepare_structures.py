#!/usr/bin/env python3
"""Validate sequence-matched PDB chains and derive aligned 3Di tokens with Foldseek."""
import argparse
import csv
import json
import shutil
import subprocess
import tempfile
from pathlib import Path

from common import read_fasta, read_mapping, record_run, require_qualified_ids, sha256, write_fasta


def select_chain(path, sequence, output):
    from Bio.PDB import PDBIO, PDBParser, Select
    from Bio.SeqUtils import seq1
    structure = PDBParser(QUIET=True).get_structure('protein', str(path))
    for model in structure:
        for chain in model:
            residues = [residue for residue in chain if 'CA' in residue]
            observed = ''.join(seq1(residue.resname, custom_map={'MSE': 'M'}) for residue in residues)
            if observed != sequence:
                continue
            class SelectedChain(Select):
                def accept_model(self, item):
                    return item.id == model.id

                def accept_chain(self, item):
                    return item.id == chain.id

                def accept_residue(self, item):
                    return 'CA' in item
            output.parent.mkdir(parents=True, exist_ok=True)
            writer = PDBIO()
            writer.set_structure(structure)
            writer.save(str(output), SelectedChain())
            mean_bfactor = sum(float(residue['CA'].bfactor) for residue in residues) / len(residues)
            return chain.id, mean_bfactor
        break
    return None


def describe(foldseek, pdb, sequence):
    with tempfile.TemporaryDirectory(prefix='afp_3di_') as temp:
        output = Path(temp)/'descriptor.tsv'
        subprocess.run([foldseek, 'structureto3didescriptor', '--threads', '1',
                        '--chain-name-mode', '1', str(pdb), str(output)],
                       check=True, capture_output=True, text=True)
        for line in output.read_text().splitlines():
            fields = line.split('\t')
            if len(fields) >= 3 and fields[1].upper() == sequence and len(fields[2]) == len(sequence):
                return fields[2].lower()
    raise ValueError('Foldseek did not produce a chain matching the query sequence.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--query-fasta', type=Path, required=True)
    parser.add_argument('--pdb-dir', type=Path, required=True, help='Existing inputs named <qualified_seq_id>.pdb.')
    parser.add_argument('--out-dir', type=Path, required=True)
    parser.add_argument('--mapping-csv', type=Path, help='UniProt mapping for optional AlphaFold DB retrieval.')
    parser.add_argument('--download-afdb', action='store_true')
    parser.add_argument('--foldseek', default='foldseek')
    parser.add_argument('--skip-3di', action='store_true', help='Prepare PDB chains only; 3Di rows remain # placeholders.')
    parser.add_argument('--require-all', action='store_true', help='Fail after writing the report if any structure is unavailable.')
    args = parser.parse_args()
    queries = {sid: seq.upper() for sid, seq in read_fasta(args.query_fasta).items()}
    require_qualified_ids(queries)
    mapping = read_mapping(args.mapping_csv) if args.mapping_csv else {}
    if args.download_afdb and not args.mapping_csv:
        parser.error('--mapping-csv is required with --download-afdb.')
    foldseek = shutil.which(args.foldseek)
    if not args.skip_3di and foldseek is None:
        parser.error('Foldseek is required; provide --foldseek or use --skip-3di for PDB preparation only.')
    if args.pdb_dir.resolve() == (args.out_dir/'pdb').resolve():
        parser.error('The output PDB directory must differ from the input directory.')
    args.out_dir.mkdir(parents=True, exist_ok=True)
    rows, three_di, source_inputs = [], {}, [args.query_fasta]
    if args.mapping_csv:
        source_inputs.append(args.mapping_csv)
    for sid, sequence in queries.items():
        source = args.pdb_dir/f'{sid}.pdb'
        url, status, reason, chain, bfactor, output_sha = '', 'missing', '', '', '', ''
        output = args.out_dir/'pdb'/f'{sid}.pdb'
        output.unlink(missing_ok=True)
        token = '#' * len(sequence)
        try:
            if not source.is_file() and args.download_afdb and mapping.get(sid):
                import requests
                accession = mapping[sid]
                response = requests.get(f'https://alphafold.ebi.ac.uk/api/prediction/{accession}', timeout=90)
                response.raise_for_status()
                candidates = response.json()
                if not candidates:
                    raise ValueError('AlphaFold DB returned no model.')
                candidate = next((item for item in candidates if int(item.get('uniprotStart', 1)) == 1), candidates[0])
                url = candidate['pdbUrl']
                response = requests.get(url, timeout=180)
                response.raise_for_status()
                source = args.out_dir/'downloads'/f'{sid}.pdb'
                source.parent.mkdir(parents=True, exist_ok=True)
                source.write_bytes(response.content)
            if not source.is_file():
                reason = 'No supplied or retrieved model.'
            else:
                source_inputs.append(source)
                selected = select_chain(source, sequence, output)
                if selected is None:
                    reason = 'No complete C-alpha chain exactly matches the query; provide a target-specific predicted model.'
                else:
                    chain, bfactor = selected
                    output_sha = sha256(output)
                    status = 'pdb_only'
                    if args.skip_3di:
                        status = 'pdb_only'
                    else:
                        token = describe(foldseek, output, sequence)
                        status = 'complete'
        except Exception as error:
            reason = f'{type(error).__name__}: {error}'
            status = '3di_failed' if output_sha else 'missing'
        three_di[sid] = token
        rows.append([sid, len(sequence), status, chain, bfactor, url, output_sha, reason])
    out_fasta = args.out_dir/'3di.fasta'
    write_fasta(out_fasta, three_di)
    with (args.out_dir/'structures.csv').open('w', newline='') as f:
        writer = csv.writer(f, lineterminator='\n')
        writer.writerow(['seq_id', 'length', 'status', 'chain', 'mean_ca_bfactor', 'source_url', 'pdb_sha256', 'reason'])
        writer.writerows(rows)
    record_run(out_fasta, list(dict.fromkeys(source_inputs)), {
        'chain_selection': 'Exact complete sequence match', 'missing_token': '#',
        'foldseek': foldseek, 'skip_3di': args.skip_3di, 'download_afdb': args.download_afdb})
    unavailable = sum(row[2] in {'missing', '3di_failed'} for row in rows)
    print(f'Wrote {len(rows)} rows; unavailable structures: {unavailable}.')
    if args.require_all and unavailable:
        raise SystemExit('Some structures remain unavailable; see structures.csv.')


if __name__ == '__main__':
    main()
