#!/usr/bin/env python3
"""Fit PCA/scaling on a manifest-defined training subset, then transform numeric feature CSVs."""
import argparse
import csv
from pathlib import Path

from common import record_run, require_qualified_ids


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['fit', 'transform'])
    parser.add_argument('--input-csv', type=Path, required=True, help='seq_id followed by numeric feature columns.')
    parser.add_argument('--out-npz', type=Path, required=True)
    parser.add_argument('--state', type=Path, required=True, help='Locally generated joblib transform state.')
    parser.add_argument('--manifest', type=Path, help='Required for fit; use the study split_manifest.csv.')
    parser.add_argument('--fit-subset', choices=['training85', 'training15'], default='training15')
    parser.add_argument('--pca-components', type=int, default=0)
    parser.add_argument('--standardize', action='store_true')
    args = parser.parse_args()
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


if __name__ == '__main__':
    main()
