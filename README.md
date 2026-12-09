# AFP-MetaStack: test set replay

This release replays the archived results for both test sets using precomputed 110-dimensional meta-feature inputs and one shared saved XGBoost meta-classifier. At a threshold of 0.5, the verified results are **1708 / 1757 correct (97.21%)** on test set 1 and **139 / 153 correct (90.85%)** on test set 2.

## Run

Tested with Python 3.11. Install the replay dependencies and run:

```bash
python -m pip install -r requirements-replay.txt
python test.py
```

The script loads the feature matrix and XGBoost model, computes predictions, and checks them against the archived reference. It does not read reference predictions to generate its predictions. No GPU, pre-trained encoder download, feature extraction, or training is needed for this replay.

By default, both test sets are evaluated. Predictions and metrics are written to `results/test_set1/` and `results/test_set2/`. To evaluate one set or choose another parent output directory:

```bash
python test.py --dataset test1
python test.py --dataset test2
python test.py --dataset all --output-dir /path/to/results
```

## Included files

- `data/test_set/pos_test.fasta`: 800 AFPs.
- `data/test_set/neg_test.fasta`: 957 non-AFPs.
- `data/independent_set/pos_independent.fasta`: 80 AFPs in test set 2.
- `data/independent_set/neg_independent.fasta`: 73 non-AFPs in test set 2.
- `data/split_manifest.csv`: sample membership, labels, sequence fingerprints, and the training-85/training-15 partition; training sequence strings are not included.
- `features/test_set1.npz`: standardized `X` of shape `(1757, 110)`, labels `y`, and sequence IDs `seq_ids`.
- `features/test_set2.npz`: standardized `X` of shape `(153, 110)`, labels `y`, and sequence IDs `seq_ids`.
- `samples.csv` in each dataset directory: row order, sample IDs, labels, lengths, and sequence checksums.
- `data/test_set/column_blocks.json`: the shared 110-column feature layout.
- `reference_predictions.csv` and `reference_metrics.json` in each dataset directory: numerical references checked after model inference.
- `provenance.json` in each dataset directory: source checksums, artifact checksums, and input provenance.
- `trained/meta_xgboost.json`: saved meta-classifier in native XGBoost format.
- `trained/meta_configuration.json`: selected model parameters and preprocessing state.

Both test sets and the inference entry point `test.py` are included. Training sequences, training scripts, and feature-extraction or structure-preparation scripts are not included. Install the lightweight dependencies in `requirements-replay.txt`; no training environment is required.

## Dataset partitions

`data/split_manifest.csv` records the archived dataset membership used in the study. The training pool and the two test sets are retained as separate partitions; the release does not create a new random train/test partition. The training pool comprises the following training-85 and training-15 subsets:

| Partition | AFPs | Non-AFPs | Total |
| --- | --- | --- | --- |
| Training pool | 7,334 | 8,482 | 15,816 |
| training-85 | 6,234 | 7,209 | 13,443 |
| training-15 | 1,100 | 1,273 | 2,373 |
| Test set 1 | 800 | 957 | 1,757 |
| Test set 2 | 80 | 73 | 153 |

The training-85/training-15 division uses stratified random splitting with `test_size=0.15`, `stratify=labels`, and `random_state=2026`. Input rows are ordered as the positive training FASTA followed by the negative training FASTA. The resulting training-15 IDs, order, and labels were checked against the saved validation-probability bundle.

The manifest contains `sample_id`, `raw_id`, `dataset`, `subset`, `dataset_row`, `subset_row`, `label`, `length`, and `sequence_sha256`. The `dataset` values are `train`, `test1`, and `test2`; `training85` and `training15` in the `subset` column correspond to training-85 and training-15. Row indices are zero-based. Dataset-prefixed `sample_id` values distinguish raw IDs that recur across datasets; use `raw_id` to join records to each test feature file. SHA256 fingerprints are calculated from concatenated, upper-case sequence lines, excluding FASTA headers and line breaks. The file identifies training samples without distributing their sequence strings.

## Feature files

`features/` contains one NPZ file per test set: `test_set1.npz` and `test_set2.npz`. Open either with `numpy.load(..., allow_pickle=False)`. Each contains `X` (float32, N × 110), `y` (int64, AFP = 1 and non-AFP = 0), and `seq_ids` (Unicode sample IDs). Within each set, rows follow the positive FASTA followed by the negative FASTA and match its `samples.csv`.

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

For test set 1, the archived GO/PPI blocks used raw sample IDs shared with the training set. A later alignment audit found that these blocks correspond to training-feature rows at those IDs, rather than the sequence-aligned test set 1 correction. This release preserves the historical inputs for numerical replay. Reproducing the archived 97.21% does not resolve that alignment issue or establish performance using corrected inputs.

Test set 2 uses its retained raw meta-inputs transformed by the original frozen training-15 scaler, with no refitting. Its IDs and labels match the released independent-set FASTA files. Both datasets use the same saved meta-classifier.

## Citation and license

Cite the AFP-MetaStack manuscript. Benchmark sequences follow [AFPDeepPred](https://doi.org/10.1021/acs.jcim.5c02024). License: MIT (`LICENSE`).
