#!/usr/bin/env python3
"""Fit training STRING/Node2Vec features or project evaluation mappings into a fixed embedding."""
import argparse
import csv
import io
import json
import time
from pathlib import Path

from common import read_mapping, record_run, write_features, write_json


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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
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
    args = parser.parse_args()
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


if __name__ == '__main__':
    main()
