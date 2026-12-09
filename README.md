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
- `features/test_set1.npz`: archived standardized `X` of shape `(1757, 110)`, labels `y`, and sequence IDs `seq_ids`.
- `reference/test_set1/samples.csv`: row order, sample IDs, labels, lengths, and sequence checksums.
- `reference/test_set1/column_blocks.json`: the 110-column feature layout.
- `reference/test_set1/reference_predictions.csv` and `reference/test_set1/reference_metrics.json`: archived numerical references used for verification after model inference.
- `reference/test_set1/provenance.json`: source checksums, artifact checksums, and snapshot provenance.
- `trained/test1_xgboost.json`: saved meta-classifier in native XGBoost format.
- `trained/test1_configuration.json`: selected model parameters and preprocessing state.

Only test set 1 samples and the inference entry point `reproduce_test1.py` are included. Training scripts, training and test set 2 data/features, and feature-extraction or structure-preparation scripts are not included. Install the lightweight dependencies in `requirements-replay.txt`; no training environment is required.

## Feature file

`features/` contains one file: `test_set1.npz`. Open it with `numpy.load(..., allow_pickle=False)`. It contains `X` (float32, 1757 × 110), `y` (int64, AFP = 1 and non-AFP = 0), and `seq_ids` (Unicode sample IDs). Rows follow the positive FASTA followed by the negative FASTA and match `reference/test_set1/samples.csv`.

The following column ranges are zero-based and half-open, `[lo, hi)`. All columns are already standardized.

| Columns | Feature block | Dimensions |
| --- | --- | --- |
| [0, 3) | `three_base_probs` | 3 |
| [3, 6) | `prob_hadamard_pairs` | 3 |
| [6, 38) | `kmer_pca_32` | 32 |
| [38, 39) | `missing_ratio` | 1 |
| [39, 51) | `disagreement_logit_12` | 12 |
| [51, 54) | `phys_pi_gravy_thr_frac` | 3 |
| [54, 55) | `mean_plddt` | 1 |
| [55, 79) | `feat_csv_go_pca_24` | 24 |
| [79, 103) | `feat_csv_ppi_pca_24` | 24 |
| [103, 110) | `robust_ood_meta_7` | 7 |

## Replay scope and provenance

The feature matrix already includes the archived first-level probabilities, auxiliary features, PCA projections, and standardization used for the saved meta-classifier. **Do not fit or apply another scaler.** This is a replay from precomputed meta-inputs, not a regeneration of encoder features or a retraining of the full pipeline.

The archived GO/PPI blocks used raw sample IDs shared with the training set. A later alignment audit found that these blocks correspond to training-feature rows at those IDs, rather than the sequence-aligned test set 1 correction. This release preserves the historical inputs for numerical replay. Reproducing the archived 97.21% does not resolve that alignment issue or establish performance using corrected inputs.

## Citation and license

Cite the AFP-MetaStack manuscript. Benchmark sequences follow [AFPDeepPred](https://doi.org/10.1021/acs.jcim.5c02024). License: MIT (`LICENSE`).
