#!/usr/bin/env python3
"""Replay saved test set 1 predictions using archived meta-inputs and XGBoost."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import xgboost as xgb
from sklearn.metrics import (accuracy_score, auc as curve_auc, confusion_matrix,
                             f1_score, matthews_corrcoef, precision_recall_curve,
                             precision_score, roc_auc_score)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, default=None)
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    folder = root/'reference/test_set1'
    provenance = json.loads((folder/'provenance.json').read_text())
    for name, info in provenance['artifacts'].items():
        path = root/name
        if hashlib.sha256(path.read_bytes()).hexdigest() != info['sha256']:
            raise SystemExit(f'Artifact checksum mismatch: {name}')
    with np.load(root/'features/test_set1.npz', allow_pickle=False) as data:
        X, y, ids = data['X'], data['y'], data['seq_ids']
    if X.shape != (1757, 110) or y.shape != (1757,) or ids.shape != (1757,):
        raise SystemExit('Unexpected feature/label/ID shapes.')
    if len(set(ids)) != 1757 or int((y == 1).sum()) != 800 or int((y == 0).sum()) != 957:
        raise SystemExit('Unexpected identifiers or class counts.')
    if not np.isfinite(X).all():
        raise SystemExit('Archived inputs must be finite.')

    model = xgb.Booster(params={'device': 'cpu', 'nthread': 1})
    model.load_model(root/'trained/test1_xgboost.json')
    if model.num_features() != X.shape[1]:
        raise SystemExit('Model and feature dimensions disagree.')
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
    with (folder/'reference_predictions.csv').open() as f:
        reference = list(csv.DictReader(f))
    if [r['seq_id'] for r in reference] != ids.tolist():
        raise SystemExit('Reference prediction order disagrees with feature IDs.')
    reference_probability = np.asarray([float(r['probability']) for r in reference])
    if not np.allclose(probability, reference_probability, atol=1e-7, rtol=0):
        raise SystemExit('Model probabilities disagree with the archived reference.')
    expected = json.loads((folder/'reference_metrics.json').read_text())
    for key, value in expected.items():
        actual = report[key]
        if isinstance(value, float):
            if abs(actual-value) > 1e-10:
                raise SystemExit(f'Metric differs from archived reference: {key}')
        elif actual != value:
            raise SystemExit(f'Metric differs from archived reference: {key}')

    output = args.output_dir or root/'results/test_set1'
    output.mkdir(parents=True, exist_ok=True)
    (output/'metrics.json').write_text(json.dumps(report, indent=2))
    with (output/'predictions.csv').open('w', newline='') as f:
        writer = csv.writer(f, lineterminator='\n')
        writer.writerow(['seq_id', 'label', 'probability', 'prediction'])
        for sid, label, p, pred in zip(ids, y, probability, prediction):
            writer.writerow([sid, int(label), format(float(p), '.17g'), int(pred)])
    print(f"Test set 1: {report['correct']}/{report['n_samples']} correct; ACC = {report['accuracy_percent']:.2f}%")
    print(json.dumps(report, indent=2))
    print(f'Outputs: {output}')


if __name__ == '__main__':
    main()
