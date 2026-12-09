#!/usr/bin/env python3
"""Evaluate either test set using precomputed features and the saved XGBoost model."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import xgboost as xgb
from sklearn.metrics import (accuracy_score, auc as curve_auc, confusion_matrix,
                             f1_score, matthews_corrcoef, precision_recall_curve,
                             precision_score, roc_auc_score)


DATASETS = {
    'test1': {'data': 'data/test_set.csv', 'features': 'features/test_set1.npz', 'output': 'test_set1'},
    'test2': {'data': 'data/independent_set.csv', 'features': 'features/test_set2.npz', 'output': 'test_set2'},
}


def evaluate(root, dataset, model, output_root):
    selected = DATASETS[dataset]
    with np.load(root/selected['features'], allow_pickle=False) as data:
        X, y, ids = data['X'], data['y'], data['seq_ids']
    n = len(ids)
    dimensions = model.num_features()
    if X.shape != (n, dimensions) or y.shape != (n,) or ids.shape != (n,):
        raise SystemExit('Unexpected feature/label/ID shapes.')
    if len(set(ids)) != n or set(np.unique(y).tolist()) != {0, 1}:
        raise SystemExit('Expected unique identifiers and both binary classes.')
    with (root/selected['data']).open() as f:
        sequences = list(csv.DictReader(f))
    if [row['seq_id'] for row in sequences] != ids.tolist():
        raise SystemExit('Dataset CSV order disagrees with feature IDs.')
    if not np.array_equal([int(row['label']) for row in sequences], y):
        raise SystemExit('Dataset CSV labels disagree with feature labels.')
    if any(not row['sequence'].strip() for row in sequences):
        raise SystemExit('Dataset CSV contains an empty sequence.')
    if not np.isfinite(X).all():
        raise SystemExit('Archived inputs must be finite.')
    # Predictions are computed from X and the model, not read from reference scores.
    probability = model.predict(xgb.DMatrix(X))
    prediction = (probability >= .5).astype(np.int64)
    tn, fp, fn, tp = confusion_matrix(y, prediction, labels=[0, 1]).ravel()
    pr_precision, pr_recall, _ = precision_recall_curve(y, probability)
    report = {
        'n_samples': len(y), 'correct': int(np.sum(prediction == y)), 'threshold': .5,
        'accuracy': float(accuracy_score(y, prediction)), 'accuracy_percent': float(100*accuracy_score(y, prediction)),
        'sensitivity': float(tp/(tp+fn)), 'specificity': float(tn/(tn+fp)),
        'precision': float(precision_score(y, prediction)), 'mcc': float(matthews_corrcoef(y, prediction)),
        'auc': float(roc_auc_score(y, probability)), 'aupr': float(curve_auc(pr_recall, pr_precision)),
        'f1': float(f1_score(y, prediction)),
        'confusion_matrix': {'tn': int(tn), 'fp': int(fp), 'fn': int(fn), 'tp': int(tp)},
    }
    output = output_root/selected['output']
    output.mkdir(parents=True, exist_ok=True)
    (output/'metrics.json').write_text(json.dumps(report, indent=2))
    with (output/'predictions.csv').open('w', newline='') as f:
        writer = csv.writer(f, lineterminator='\n')
        writer.writerow(['seq_id', 'label', 'probability', 'prediction'])
        for sid, label, p, pred in zip(ids, y, probability, prediction):
            writer.writerow([sid, int(label), format(float(p), '.17g'), int(pred)])
    print(f"{dataset}: {report['correct']}/{report['n_samples']} correct; ACC = {report['accuracy_percent']:.2f}%")
    print(json.dumps(report, indent=2))
    print(f'Outputs: {output}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', choices=['test1', 'test2', 'all'], default='all',
                        help='Dataset to evaluate; defaults to both test sets.')
    parser.add_argument('--output-dir', type=Path, default=None,
                        help='Parent output directory; each test set gets its own subdirectory.')
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    model = xgb.Booster(params={'device': 'cpu', 'nthread': 1})
    model.load_model(root/'trained/meta_xgboost.json')
    output_root = args.output_dir or root/'results'
    for dataset in DATASETS if args.dataset == 'all' else [args.dataset]:
        evaluate(root, dataset, model, output_root)


if __name__ == '__main__':
    main()
