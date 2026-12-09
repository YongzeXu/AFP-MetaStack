# Archived test set 1 inputs

`meta_features.npz` can be opened with `numpy.load(..., allow_pickle=False)`:

- `X`: float32, `(1757, 110)`, already-standardized meta-inputs.
- `y`: int64, `(1757,)`, AFP = 1 and non-AFP = 0.
- `seq_ids`: Unicode IDs, `(1757,)`.

All rows follow `samples.csv` and the released positive FASTA followed by negative FASTA. `column_blocks.json` uses zero-based, half-open `[lo, hi)` column ranges.

Run `python reproduce_test1.py` from the repository root to load the saved model and recompute the predictions and metrics. The numerical references are checked after inference, not used as predictions.

These are historical model inputs, including the original raw-ID GO/PPI alignment. They are not the later sequence-aligned correction. See `provenance.json` and the repository README for the scope of this replay.
