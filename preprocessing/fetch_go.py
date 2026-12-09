#!/usr/bin/env python3
"""Build GO binary vectors using a fixed vocabulary or fit a vocabulary on training mappings."""
import argparse
import csv
import io
import json
import re
import time
from collections import Counter
from pathlib import Path

from common import read_mapping, record_run, write_features, write_json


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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mapping-csv', type=Path, required=True)
    parser.add_argument('--out-csv', type=Path, required=True)
    parser.add_argument('--cache-json', type=Path, required=True, help='Read/write accession-to-GO response cache.')
    parser.add_argument('--vocabulary', type=Path, default=Path(__file__).with_name('go_vocabulary.json'))
    parser.add_argument('--fit-vocabulary', action='store_true', help='Fit using training mappings only, and write --vocabulary.')
    parser.add_argument('--top-k', type=int, default=128)
    parser.add_argument('--offline', action='store_true', help='Require all mapped accessions to be cached.')
    parser.add_argument('--request-delay', type=float, default=1.0)
    args = parser.parse_args()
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


if __name__ == '__main__':
    main()
