# AFP-MetaStack

Evaluate both test sets using precomputed meta-features and the saved XGBoost meta-classifier.

## Manuscript version

Release: [v1.0.1](https://github.com/YongzeXu/AFP-MetaStack/releases/tag/v1.0.1).

Commit: recorded in the [v1.0.1 release notes](https://github.com/YongzeXu/AFP-MetaStack/releases/tag/v1.0.1).

To use this version in a local clone:

```bash
git checkout v1.0.1
```

## Run

Tested with Python 3.11. Install the required dependencies and run:

```bash
python -m pip install -r requirements.txt
python test.py
```

Evaluation uses precomputed features and the saved model and runs on CPU.

By default, both test sets are evaluated. Predictions and metrics are written to `results/test_set1/` and `results/test_set2/`. To evaluate one set or choose another parent output directory:

```bash
python test.py --dataset test1
python test.py --dataset test2
python test.py --dataset all --output-dir /path/to/results
```

## Included files

- `data/test_set.csv` and `data/independent_set.csv`: test set 1 and test set 2, respectively; columns are `seq_id`, `sequence`, and `label` (AFP = 1, non-AFP = 0).
- `split_manifest.csv`: sample membership and dataset partitions.
- `features/`: one precomputed feature file per test set.
- `trained/`: the saved XGBoost meta-classifier and selected parameters.
- `test.py`: prediction and metric calculation.
- `requirements.txt`: required Python packages.
- `preprocessing/`: input-preparation scripts and [usage instructions](preprocessing/README.md).

## Selected configuration

The selected encoder, base-classifier, preprocessing, sample-weighting, and XGBoost settings are recorded in [trained/meta_configuration.json](trained/meta_configuration.json).

## Dataset partitions

`split_manifest.csv` records the archived dataset membership used in the study. The training pool and the two test sets are retained as separate partitions; the release does not create a new random train/test partition. The training pool comprises the following training-85 and training-15 subsets:

| Partition | AFPs | Non-AFPs | Total |
| --- | --- | --- | --- |
| Training pool | 7,334 | 8,482 | 15,816 |
| training-85 | 6,234 | 7,209 | 13,443 |
| training-15 | 1,100 | 1,273 | 2,373 |
| Test set 1 | 800 | 957 | 1,757 |
| Test set 2 | 80 | 73 | 153 |

The training-85/training-15 division uses stratified random splitting with `test_size=0.15`, `stratify=labels`, and `random_state=2026`. Input rows are ordered as the positive training FASTA followed by the negative training FASTA.

The manifest contains `sample_id`, `raw_id`, `dataset`, `subset`, `dataset_row`, `subset_row`, `label`, `length`, and `sequence_sha256`. The `dataset` values are `train`, `test1`, and `test2`; `training85` and `training15` in the `subset` column correspond to training-85 and training-15. Row indices are zero-based. Each `sample_id` combines the dataset name and `raw_id` to uniquely identify a record. Use `raw_id` to join records to each test feature file. SHA256 fingerprints are calculated from concatenated, upper-case sequence lines, excluding FASTA headers and line breaks.

## Feature files

`features/` contains one NPZ file per test set: `test_set1.npz` and `test_set2.npz`. Open either with `numpy.load(..., allow_pickle=False)`. Each contains `X` (float32, N × 110), `y` (int64, AFP = 1 and non-AFP = 0), and `seq_ids` (Unicode sample IDs). Rows match the corresponding dataset CSV, with AFPs followed by non-AFPs. Sample membership, lengths, and sequence hashes are provided in `split_manifest.csv`.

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

## Evaluation scope and data provenance

The feature matrix already includes the archived first-level probabilities, auxiliary features, PCA projections, and standardization used for the saved meta-classifier. The provided meta-features are already standardized and are used directly as inputs to the saved meta-classifier.

Test set 2 uses its retained raw meta-inputs transformed by the original frozen training-15 scaler, with no refitting. Its IDs and labels match `data/independent_set.csv`. Both datasets use the same saved meta-classifier.

The test script reproduces archived inputs. Trained first-level MLP checkpoints and historical fitted PCA states are not included, so end-to-end regeneration is not established. Archived test set 1 GO/PPI inputs used training-feature rows matched by shared raw IDs; performance with sequence-aligned inputs requires a separate evaluation.

## Citation and license

Cite the AFP-MetaStack manuscript. Benchmark sequences follow [AFPDeepPred](https://doi.org/10.1021/acs.jcim.5c02024). License: MIT (`LICENSE`).
