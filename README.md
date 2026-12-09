# AFP-MetaStack: test set 1 replay

This release replays the archived test set 1 result using the saved 110-dimensional meta-feature inputs and the saved XGBoost meta-classifier. The verified result is **1708 / 1757 correct, ACC = 97.21%** at a threshold of 0.5.

## Run

Tested with Python 3.11. Install the replay dependencies and run:

```bash
python -m pip install -r requirements-replay.txt
python reproduce_test1.py
```

The script loads the feature matrix and XGBoost model, computes predictions, and checks them against the archived reference. It does not read reference predictions to generate its predictions. No GPU, pre-trained encoder download, feature extraction, or training is needed for this replay.

Outputs are written to `results/test_set1/predictions.csv` and `results/test_set1/metrics.json`. To use another output directory:

```bash
python reproduce_test1.py --output-dir /path/to/results
```

## Included files

- `data/test_set/pos_test.fasta`: 800 AFPs.
- `data/test_set/neg_test.fasta`: 957 non-AFPs.
- `features/test_set1/meta_features.npz`: archived standardized `X` of shape `(1757, 110)`, labels `y`, and sequence IDs `seq_ids`.
- `features/test_set1/samples.csv`: row order, sample IDs, labels, lengths, and sequence checksums.
- `features/test_set1/column_blocks.json`: the 110-column feature layout.
- `features/test_set1/reference_predictions.csv` and `reference_metrics.json`: archived numerical references used for verification after model inference.
- `features/test_set1/provenance.json`: source checksums, artifact checksums, and snapshot provenance.
- `trained/test1_xgboost.json`: saved meta-classifier in native XGBoost format.
- `trained/test1_configuration.json`: selected model parameters and preprocessing state.
- `classifier_scripts/`: retained classifier implementation for reference; the replay entry point is `reproduce_test1.py`.

Only test set 1 samples are included. Training and test set 2 data and features are not included. Feature-extraction and structure-preparation scripts have been removed from this release.

## Replay scope and provenance

The feature matrix already includes the archived first-level probabilities, auxiliary features, PCA projections, and standardization used for the saved meta-classifier. **Do not fit or apply another scaler.** This is a replay from precomputed meta-inputs, not a regeneration of encoder features or a retraining of the full pipeline.

The archived GO/PPI blocks used raw sample IDs shared with the training set. A later alignment audit found that these blocks correspond to training-feature rows at those IDs, rather than the sequence-aligned test set 1 correction. This release preserves the historical inputs for numerical replay. Reproducing the archived 97.21% does not resolve that alignment issue or establish performance using corrected inputs.

## Citation and license

Cite the AFP-MetaStack manuscript. Benchmark sequences follow [AFPDeepPred](https://doi.org/10.1021/acs.jcim.5c02024). License: MIT (`LICENSE`).
