#!/usr/bin/env python3
"""Prepare AFP-MetaStack inputs through seven preprocessing subcommands."""
from __future__ import annotations
import argparse
import csv
import hashlib
import io
import json
import re
import shutil
import subprocess
import sys
import tempfile
import time
from collections import Counter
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

def run_sequences(argv=None):
    parser = argparse.ArgumentParser(prog=f'{Path(sys.argv[0]).name} sequences', description='Convert one dataset CSV to a FASTA with dataset-qualified sample IDs.')
    parser.add_argument('--input-csv', type=Path, required=True)
    parser.add_argument('--split', required=True, choices=['train', 'test1', 'test2'])
    parser.add_argument('--out-fasta', type=Path, required=True)
    args = parser.parse_args(argv)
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

def run_mapping(argv=None):
    parser = argparse.ArgumentParser(prog=f'{Path(sys.argv[0]).name} mapping', description='Select the highest-bit-score UniProt BLAST hit for each query, retaining no-hit rows.')
    parser.add_argument('--query-fasta', type=Path, required=True)
    parser.add_argument('--blast-tsv', type=Path, required=True, help='BLAST outfmt 6 (the standard 12 columns).')
    parser.add_argument('--blast-db', help='Run blastp first against this local database; otherwise parse --blast-tsv.')
    parser.add_argument('--blastp', default='blastp')
    parser.add_argument('--threads', type=int, default=8)
    parser.add_argument('--out-csv', type=Path, required=True)
    args = parser.parse_args(argv)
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

def run_structures(argv=None):
    parser = argparse.ArgumentParser(prog=f'{Path(sys.argv[0]).name} structures', description='Validate sequence-matched PDB chains and derive aligned 3Di tokens with Foldseek.')
    parser.add_argument('--query-fasta', type=Path, required=True)
    parser.add_argument('--pdb-dir', type=Path, required=True, help='Existing inputs named <qualified_seq_id>.pdb.')
    parser.add_argument('--out-dir', type=Path, required=True)
    parser.add_argument('--mapping-csv', type=Path, help='UniProt mapping for optional AlphaFold DB retrieval.')
    parser.add_argument('--download-afdb', action='store_true')
    parser.add_argument('--foldseek', default='foldseek')
    parser.add_argument('--skip-3di', action='store_true', help='Prepare PDB chains only; 3Di rows remain # placeholders.')
    parser.add_argument('--require-all', action='store_true', help='Fail after writing the report if any structure is unavailable.')
    args = parser.parse_args(argv)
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

def annotations(accessions, cache, delay):
    terms = dict(cache.get('annotations', {}))
    missing = sorted(set(accessions) - set(terms))
    if not missing:
        return terms
    import requests
    session = requests.Session()
    session.headers['User-Agent'] = 'AFP-MetaStack-preprocessing/1.0'
    responses = cache.setdefault('responses', [])
    for start in range(0, len(missing), 25):
        batch = missing[start:start + 25]
        response = session.get('https://rest.uniprot.org/uniprotkb/stream', params={
            'query': ' OR '.join(f'(accession:{acc})' for acc in batch),
            'format': 'tsv', 'fields': 'accession,go_f,go_p,go_c'}, timeout=180)
        response.raise_for_status()
        parsed = {}
        for row in csv.reader(io.StringIO(response.text), delimiter='\t'):
            if row and row[0] in batch:
                parsed[row[0]] = sorted(set(re.findall(r'GO:\d{7}', '\t'.join(row[1:]))))
        terms.update({acc: parsed.get(acc, []) for acc in batch})
        responses.append({'accessions': batch, 'url': response.url,
                          'uniprot_release': response.headers.get('X-UniProt-Release'),
                          'release_date': response.headers.get('X-UniProt-Release-Date'),
                          'http_date': response.headers.get('Date'), 'tsv': response.text})
        cache['annotations'] = terms
        time.sleep(delay)
    return terms

def run_go(argv=None):
    parser = argparse.ArgumentParser(prog=f'{Path(sys.argv[0]).name} go', description='Build GO binary vectors using a fixed vocabulary or fit a vocabulary on training mappings.')
    parser.add_argument('--mapping-csv', type=Path, required=True)
    parser.add_argument('--out-csv', type=Path, required=True)
    parser.add_argument('--cache-json', type=Path, required=True, help='Read/write accession-to-GO response cache.')
    parser.add_argument('--vocabulary', type=Path, default=Path(__file__).with_name('go_vocabulary.json'))
    parser.add_argument('--fit-vocabulary', action='store_true', help='Fit using training mappings only, and write --vocabulary.')
    parser.add_argument('--top-k', type=int, default=128)
    parser.add_argument('--offline', action='store_true', help='Require all mapped accessions to be cached.')
    parser.add_argument('--request-delay', type=float, default=1.0)
    args = parser.parse_args(argv)
    mapping = read_mapping(args.mapping_csv)
    if args.fit_vocabulary and any(not sid.startswith('train__') for sid in mapping):
        raise ValueError('Vocabulary fitting accepts training mappings only.')
    accessions = sorted({acc for acc in mapping.values() if acc})
    cache = json.loads(args.cache_json.read_text()) if args.cache_json.exists() else {'annotations': {}}
    if args.offline and any(acc not in cache.get('annotations', {}) for acc in accessions):
        raise ValueError('Offline annotation cache is incomplete.')
    terms = annotations(accessions, cache, args.request_delay)
    cache['annotations'] = terms
    write_json(args.cache_json, cache)
    if args.fit_vocabulary:
        counts = Counter(term for acc in accessions for term in set(terms.get(acc, [])))
        vocabulary = sorted(counts, key=lambda term: (-counts[term], term))[:args.top_k]
        write_json(args.vocabulary, vocabulary)
    else:
        vocabulary = json.loads(args.vocabulary.read_text())
    if not vocabulary or len(vocabulary) != len(set(vocabulary)):
        raise ValueError('Expected a nonempty vocabulary of unique GO identifiers.')
    ids = list(mapping)
    rows = []
    for sid in ids:
        observed = set(terms.get(mapping[sid], []))
        rows.append([int(term in observed) for term in vocabulary])
    write_features(args.out_csv, ids, [f"go_{term.replace(':', '_')}" for term in vocabulary], rows)
    record_run(args.out_csv, [args.mapping_csv, args.vocabulary, args.cache_json], {
        'vocabulary_fitted': args.fit_vocabulary, 'dimensions': len(vocabulary),
        'evidence_code_filter': None, 'missing_features': 'zero vector'})
    print(f'Wrote {len(ids)} rows and {len(vocabulary)} GO columns.')

class Resources:
    def __init__(self, path, base_url, offline, delay):
        self.path, self.base, self.offline, self.delay = path, base_url.rstrip('/'), offline, delay
        self.cache = json.loads(path.read_text()) if path.exists() else {}
        self.cache.setdefault('taxid', {})
        self.cache.setdefault('string_id', {})
        self.cache.setdefault('networks', {})
        recorded = self.cache.get('string_base_url')
        if recorded and recorded != self.base:
            raise ValueError('Cache STRING version differs from --string-base-url.')
        self.cache['string_base_url'] = self.base
        self.session = None

    def request(self, method, url, allow_not_found=False, **kwargs):
        if self.offline:
            raise ValueError(f'Offline cache is incomplete for {url}')
        if self.session is None:
            import requests
            self.session = requests.Session()
            self.session.headers['User-Agent'] = 'AFP-MetaStack-preprocessing/1.0'
        response = self.session.request(method, url, timeout=180, **kwargs)
        if response.status_code != 404 or not allow_not_found:
            response.raise_for_status()
        time.sleep(self.delay)
        return response

    def identify(self, accessions):
        for acc in sorted(set(accessions)):
            if acc not in self.cache['taxid']:
                response = self.request('GET', 'https://rest.uniprot.org/uniprotkb/stream', params={
                    'query': f'accession:{acc}', 'format': 'tsv', 'fields': 'accession,organism_id'})
                rows = list(csv.reader(io.StringIO(response.text), delimiter='\t'))
                self.cache['taxid'][acc] = next((row[1] for row in rows[1:] if len(row) > 1 and row[0] == acc), '')
                self.save()
            taxid = self.cache['taxid'][acc]
            if acc not in self.cache['string_id']:
                if not taxid:
                    self.cache['string_id'][acc] = ''
                else:
                    response = self.request('GET', self.base + '/api/json/get_string_ids', allow_not_found=True, params={
                        'identifiers': acc, 'species': taxid, 'caller_identity': 'AFP-MetaStack'})
                    rows = [] if response.status_code == 404 else response.json()
                    self.cache['string_id'][acc] = rows[0].get('stringId', '') if rows else ''
                self.save()
        return self.cache['taxid'], self.cache['string_id']

    def network(self, identifiers, taxid, score):
        key = json.dumps([str(taxid), int(score), list(identifiers)], separators=(',', ':'))
        if key not in self.cache['networks']:
            response = self.request('POST', self.base + '/api/tsv/network', allow_not_found=True, data={
                'identifiers': '\r'.join(identifiers), 'species': str(taxid),
                'required_score': score, 'caller_identity': 'AFP-MetaStack'})
            edges = []
            for row in csv.DictReader(io.StringIO('' if response.status_code == 404 else response.text), delimiter='\t'):
                edges.append([row['stringId_A'], row['stringId_B'], float(row['score'])])
            self.cache['networks'][key] = edges
            self.save()
        return self.cache['networks'][key]

    def save(self):
        write_json(self.path, self.cache)

def read_vectors(path):
    import numpy as np
    with path.open() as f:
        reader = csv.DictReader(f)
        fields = reader.fieldnames
        if not fields or fields[0] != 'string_id':
            raise ValueError('Node-vector CSV must start with string_id.')
        vectors = {}
        for row in reader:
            if row['string_id'] in vectors:
                raise ValueError('Duplicate STRING node in the embedding.')
            vectors[row['string_id']] = np.array([float(row[k]) for k in fields[1:]], dtype=float)
    return vectors, fields[1:]

def run_ppi(argv=None):
    parser = argparse.ArgumentParser(prog=f'{Path(sys.argv[0]).name} ppi', description='Fit training STRING/Node2Vec features or project evaluation mappings into a fixed embedding.')
    parser.add_argument('mode', choices=['fit', 'transform'])
    parser.add_argument('--mapping-csv', type=Path, required=True)
    parser.add_argument('--out-csv', type=Path, required=True)
    parser.add_argument('--cache-json', type=Path, required=True)
    parser.add_argument('--node-vectors', type=Path, required=True, help='Written by fit and read by transform.')
    parser.add_argument('--graph-csv', type=Path, help='Required for fit; writes all graph edges.')
    parser.add_argument('--string-base-url', default='https://version-12-0.string-db.org')
    parser.add_argument('--required-score', type=int, default=400)
    parser.add_argument('--network-chunk', type=int, default=90)
    parser.add_argument('--dimensions', type=int, default=64)
    parser.add_argument('--walk-length', type=int, default=12)
    parser.add_argument('--walks-per-node', type=int, default=30)
    parser.add_argument('--window', type=int, default=8)
    parser.add_argument('--workers', type=int, default=6)
    parser.add_argument('--seed', type=int, default=2026)
    parser.add_argument('--offline', action='store_true')
    parser.add_argument('--request-delay', type=float, default=1.0)
    args = parser.parse_args(argv)
    import numpy as np
    mapping = read_mapping(args.mapping_csv)
    if args.mode == 'fit' and any(not sid.startswith('train__') for sid in mapping):
        raise ValueError('Node2Vec fitting accepts training mappings only.')
    resources = Resources(args.cache_json, args.string_base_url, args.offline, args.request_delay)
    taxids, string_ids = resources.identify({acc for acc in mapping.values() if acc})
    if args.mode == 'fit':
        if args.graph_csv is None:
            parser.error('--graph-csv is required for fit.')
        import networkx as nx
        from node2vec import Node2Vec
        graph = nx.Graph()
        by_species = {}
        for acc in sorted(set(mapping.values()) - {''}):
            if taxids.get(acc):
                by_species.setdefault(taxids[acc], []).append(acc)
        for taxid, accessions in sorted(by_species.items()):
            for start in range(0, len(accessions), args.network_chunk):
                for u, v, weight in resources.network(accessions[start:start + args.network_chunk], taxid, args.required_score):
                    previous = graph[u][v]['weight'] if graph.has_edge(u, v) else 0
                    graph.add_edge(u, v, weight=max(previous, weight))
        for acc in sorted(set(mapping.values()) - {''}):
            sid = string_ids.get(acc)
            if sid:
                graph.add_edge(sid, sid, weight=1e-4)
        if not graph:
            raise ValueError('No mapped STRING nodes are available to fit Node2Vec.')
        args.graph_csv.parent.mkdir(parents=True, exist_ok=True)
        with args.graph_csv.open('w', newline='') as f:
            writer = csv.writer(f, lineterminator='\n')
            writer.writerow(['string_id_a', 'string_id_b', 'weight'])
            writer.writerows((u, v, info['weight']) for u, v, info in graph.edges(data=True))
        model = Node2Vec(graph, dimensions=args.dimensions, walk_length=args.walk_length,
                         num_walks=args.walks_per_node, workers=args.workers,
                         weight_key='weight', seed=args.seed, quiet=True)
        fitted = model.fit(window=args.window, min_count=1, batch_words=4)
        columns = [f'ppi_e{i+1}' for i in range(args.dimensions)]
        vectors = {str(sid): np.asarray(fitted.wv[str(sid)], dtype=float) for sid in graph.nodes()}
        args.node_vectors.parent.mkdir(parents=True, exist_ok=True)
        with args.node_vectors.open('w', newline='') as f:
            writer = csv.writer(f, lineterminator='\n')
            writer.writerow(['string_id', *columns])
            writer.writerows([sid, *values] for sid, values in sorted(vectors.items()))
    else:
        vectors, columns = read_vectors(args.node_vectors)
    ids, rows, assignments = list(mapping), [], {}
    for sid in ids:
        acc = mapping[sid]
        node = string_ids.get(acc, '')
        if node in vectors:
            vector, method = vectors[node], 'mapped_reference_embedding'
        elif node and args.mode == 'transform':
            neighbors = set()
            for u, v, _ in resources.network([acc], taxids[acc], args.required_score):
                if u == node and v in vectors:
                    neighbors.add(v)
                if v == node and u in vectors:
                    neighbors.add(u)
            if neighbors:
                vector = np.mean([vectors[name] for name in sorted(neighbors)], axis=0)
                method = 'mean_of_available_one_hop_neighbors'
            else:
                vector, method = np.zeros(len(columns)), 'zero_vector'
        else:
            vector, method = np.zeros(len(columns)), 'zero_vector'
        rows.append([format(float(value), '.8f') for value in vector])
        assignments[sid] = {'string_id': node, 'method': method}
    write_features(args.out_csv, ids, columns, rows)
    resources.save()
    settings = {key: value for key, value in vars(args).items() if key not in {
        'mapping_csv', 'out_csv', 'cache_json', 'node_vectors', 'graph_csv'}}
    record_run(args.out_csv, [args.mapping_csv, args.node_vectors, args.cache_json], settings,
               feature_assignments=assignments, graph_refitted=args.mode == 'fit')
    print(f'Wrote {len(ids)} rows and {len(columns)} PPI columns.')

def run_embeddings(argv=None):
    parser = argparse.ArgumentParser(prog=f'{Path(sys.argv[0]).name} embeddings', description='Extract frozen ESM-2, SaProt, or GearNet representations for prepared sequence IDs.')
    parser.add_argument('--encoder', choices=['esm2', 'saprot', 'gearnet'], required=True)
    parser.add_argument('--query-fasta', type=Path, required=True)
    parser.add_argument('--model', type=Path, required=True, help='Local encoder directory or GearNet checkpoint.')
    parser.add_argument('--out-npz', type=Path, required=True)
    parser.add_argument('--3di-fasta', dest='three_di_fasta', type=Path)
    parser.add_argument('--pdb-dir', type=Path)
    parser.add_argument('--device', default='auto')
    parser.add_argument('--batch-size', type=int, default=8)
    parser.add_argument('--token-bins', type=int, default=8)
    parser.add_argument('--seed', type=int, default=2026)
    args = parser.parse_args(argv)
    if args.encoder == 'gearnet' and args.pdb_dir is None:
        parser.error('--pdb-dir is required for GearNet.')
    import numpy as np
    import torch
    from encoders import build_token_embeddings, gearnet_embeddings, make_saprot_input, set_seed
    queries = {sid: seq.upper() for sid, seq in read_fasta(args.query_fasta).items()}
    require_qualified_ids(queries)
    ids = list(queries)
    set_seed(args.seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu') if args.device == 'auto' else torch.device(args.device)
    inputs, failures = [args.query_fasta], {}
    settings = {'encoder': args.encoder, 'model': str(args.model), 'device': str(device), 'seed': args.seed}
    if args.encoder == 'gearnet':
        X, mask, failures = gearnet_embeddings(ids, args.pdb_dir, args.model, device)
        arrays = {'X': X, 'structure_mask': mask}
        inputs.append(args.model)
    else:
        text = queries
        limit = 1022 if args.encoder == 'esm2' else 2046
        if args.encoder == 'saprot':
            tokens = read_fasta(args.three_di_fasta) if args.three_di_fasta else {}
            if args.three_di_fasta:
                require_qualified_ids(tokens)
                inputs.append(args.three_di_fasta)
            if any(len(tokens.get(sid, '')) > len(seq) for sid, seq in queries.items()):
                raise ValueError('3Di sequence is longer than its corresponding amino-acid sequence.')
            text = {sid: make_saprot_input(seq, tokens.get(sid, '').lower(), '#') for sid, seq in queries.items()}
        bins, dimensions = build_token_embeddings(ids, text, args.model, args.batch_size,
                                                  limit, args.token_bins, device)
        if dimensions != 1280:
            raise ValueError('The selected ESM-2 and SaProt encoders must each produce 1280 features.')
        arrays = {'X': bins.mean(axis=1).astype(np.float32), 'token_bins': bins}
        settings.update({'max_length': limit, 'token_bins': args.token_bins, 'batch_size': args.batch_size})
        inputs.extend(path for name in ['config.json', 'model.safetensors', 'pytorch_model.bin']
                      if (path := args.model/name).is_file())
    args.out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out_npz, seq_ids=np.asarray(ids, dtype=str), **arrays)
    record_run(args.out_npz, inputs, settings, missing_or_failed=failures)
    print(f'Wrote {args.out_npz}: {arrays["X"].shape}; missing/failed structures: {len(failures)}')
    if args.encoder == 'gearnet' and failures:
        print('See the .run.json record for missing structures and extraction failures.')

def run_transform(argv=None):
    parser = argparse.ArgumentParser(prog=f'{Path(sys.argv[0]).name} transform', description='Fit PCA/scaling on a manifest-defined training subset, then transform numeric feature CSVs.')
    parser.add_argument('mode', choices=['fit', 'transform'])
    parser.add_argument('--input-csv', type=Path, required=True, help='seq_id followed by numeric feature columns.')
    parser.add_argument('--out-npz', type=Path, required=True)
    parser.add_argument('--state', type=Path, required=True, help='Locally generated joblib transform state.')
    parser.add_argument('--manifest', type=Path, help='Required for fit; use the study split_manifest.csv.')
    parser.add_argument('--fit-subset', choices=['training85', 'training15'], default='training15')
    parser.add_argument('--pca-components', type=int, default=0)
    parser.add_argument('--standardize', action='store_true')
    args = parser.parse_args(argv)
    import joblib
    import numpy as np
    from sklearn.decomposition import PCA
    from sklearn.preprocessing import StandardScaler
    with args.input_csv.open() as f:
        reader = csv.DictReader(f)
        fields = reader.fieldnames or []
        if not fields or fields[0] != 'seq_id' or len(fields) < 2:
            raise ValueError('CSV requires seq_id followed by numeric feature columns.')
        rows = list(reader)
    ids = [row['seq_id'] for row in rows]
    require_qualified_ids(ids)
    X = np.asarray([[float(row[name]) for name in fields[1:]] for row in rows], dtype=np.float64)
    if X.ndim != 2 or not len(X) or not np.isfinite(X).all():
        raise ValueError('Expected a nonempty finite numeric feature matrix.')
    inputs = [args.input_csv]
    if args.mode == 'fit':
        if args.manifest is None:
            parser.error('--manifest is required for fit.')
        with args.manifest.open() as f:
            selected = sorted((row for row in csv.DictReader(f) if row['subset'] == args.fit_subset),
                              key=lambda row: int(row['subset_row']))
        fit_ids = [row['sample_id'] for row in selected]
        if not fit_ids or any(not sid.startswith('train__') for sid in fit_ids):
            raise ValueError('Fit rows must belong to the training partition.')
        lookup = {sid: index for index, sid in enumerate(ids)}
        if any(sid not in lookup for sid in fit_ids):
            raise ValueError('Feature CSV does not contain every selected training ID.')
        fitted = X[[lookup[sid] for sid in fit_ids]]
        pca = None
        if args.pca_components:
            if args.pca_components > min(fitted.shape):
                raise ValueError('PCA dimension exceeds the training subset size or feature dimension.')
            pca = PCA(n_components=args.pca_components, random_state=2026)
            fitted = pca.fit_transform(fitted)
        scaler = StandardScaler().fit(fitted) if args.standardize else None
        state = {'columns': fields[1:], 'pca': pca, 'scaler': scaler, 'fit_ids': fit_ids}
        args.state.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(state, args.state)
        inputs.append(args.manifest)
    else:
        state = joblib.load(args.state)
        if state['columns'] != fields[1:]:
            raise ValueError('Feature columns differ from the fitted transform state.')
    if state['pca'] is not None:
        X = state['pca'].transform(X)
    if state['scaler'] is not None:
        X = state['scaler'].transform(X)
    args.out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out_npz, seq_ids=np.asarray(ids, dtype=str), X=X.astype(np.float32))
    record_run(args.out_npz, [*inputs, args.state], {
        'mode': args.mode, 'fit_rows': len(state['fit_ids']), 'output_dimensions': X.shape[1],
        'pca': state['pca'] is not None, 'standardization': state['scaler'] is not None})
    print(f'Wrote {args.out_npz}: {X.shape}')

COMMANDS = {
    'sequences': run_sequences,
    'mapping': run_mapping,
    'structures': run_structures,
    'go': run_go,
    'ppi': run_ppi,
    'embeddings': run_embeddings,
    'transform': run_transform,
}

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=COMMANDS)
    args = parser.parse_args(sys.argv[1:2])
    COMMANDS[args.command](sys.argv[2:])


if __name__ == '__main__':
    main()
