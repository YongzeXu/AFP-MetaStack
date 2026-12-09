# Input preparation

Prepare structural, GO, and PPI inputs and frozen encoder representations. To evaluate the bundled features, use the root `test.py` directly.

## Setup

Use Python 3.11 in a separate environment:

```bash
python -m pip install -r preprocessing/requirements.txt
```

Tested encoder stack: PyTorch 2.10.0 and Transformers 4.48.1. GearNet additionally requires TorchDrug 0.2.1 and compatible torch-scatter/torch-cluster builds. Install BLAST+ for mapping and Foldseek for 3Di generation (tested: 10.941cd33). See [TorchDrug installation](https://torchdrug.ai/docs/installation.html).

Each command supports `--help`. Examples use test set 1; use the corresponding paths for test set 2. Keep dataset-prefixed IDs (`train__`, `test1__`, `test2__`) throughout preparation. For training, supply the same CSV columns with `--split train`; obtain sequences separately and match them to `split_manifest.csv`.

## 1. Prepare sequences

```bash
python preprocessing/preprocess.py sequences \
  --input-csv data/test_set.csv --split test1 \
  --out-fasta work/test1/sequences.fasta
python preprocessing/preprocess.py sequences \
  --input-csv data/independent_set.csv --split test2 \
  --out-fasta work/test2/sequences.fasta
```

## 2. Map to UniProt

Use a local Swiss-Prot FASTA from the selected release:

```bash
makeblastdb -in /path/to/uniprot_sprot.fasta -dbtype prot -out work/swissprot
python preprocessing/preprocess.py mapping \
  --query-fasta work/test1/sequences.fasta \
  --blast-db work/swissprot --blast-tsv work/test1/blast.tsv \
  --out-csv work/test1/mapping.csv
```

The highest-bit-score BLAST hit is retained; no-hit accessions remain empty. Omit `--blast-db` to read an existing standard 12-column outfmt 6 file.

## 3. Prepare structures and 3Di

Supply PDB files named `<qualified_seq_id>.pdb`, or retrieve AlphaFold DB models:

```bash
python preprocessing/preprocess.py structures \
  --query-fasta work/test1/sequences.fasta \
  --mapping-csv work/test1/mapping.csv --download-afdb \
  --pdb-dir /path/to/supplied_pdbs --out-dir work/test1/structures \
  --foldseek /path/to/foldseek
```

Only complete C-alpha chains exactly matching the query are retained. For unmatched sequences, supply a target-specific predicted model and rerun. Outputs: `pdb/`, `3di.fasta`, and `structures.csv`. Missing 3Di tokens use `#`; `--require-all` requires all structures and 3Di inputs. B-factors represent pLDDT only when the source model encodes confidence there.

## 4. Prepare GO vectors

```bash
python preprocessing/preprocess.py go \
  --mapping-csv work/test1/mapping.csv \
  --vocabulary preprocessing/go_vocabulary.json \
  --cache-json work/test1/go_responses.json --out-csv work/test1/go.csv
```

Reuse the supplied 128-term vocabulary across datasets. All evidence codes are included; absent terms give zero vectors. Responses and retrieval metadata are cached; `--offline` reuses cached responses. Fit a new vocabulary only on training mappings.

## 5. Prepare PPI vectors

```bash
python preprocessing/preprocess.py ppi fit \
  --mapping-csv work/train/mapping.csv --cache-json work/ppi_responses.json \
  --graph-csv work/ppi_graph.csv --node-vectors work/ppi_nodes.csv \
  --out-csv work/train/ppi.csv
python preprocessing/preprocess.py ppi transform \
  --mapping-csv work/test1/mapping.csv --cache-json work/ppi_responses.json \
  --node-vectors work/ppi_nodes.csv --out-csv work/test1/ppi.csv
```

Defaults: STRING 12.0, score 400; Node2Vec dimensions 64, walk length 12, walks per node 30, window 8, seed 2026. Fit on training mappings and retain returned reference nodes. Transform reuses reference vectors or averages available one-hop neighbors; unavailable embeddings become zero vectors. It does not refit Node2Vec. Use `--workers 1` for deterministic fitting.

## 6. Extract frozen representations

Provide local [ESM-2](https://huggingface.co/facebook/esm2_t33_650M_UR50D), [SaProt](https://huggingface.co/westlake-repl/SaProt_650M_AF2), and [MC-GearNet](https://github.com/DeepGraphLearning/GearNet) checkpoints:

```bash
python preprocessing/preprocess.py embeddings --encoder esm2 \
  --query-fasta work/test1/sequences.fasta --model /path/to/esm2_t33_650M_UR50D \
  --out-npz work/test1/esm2.npz
python preprocessing/preprocess.py embeddings --encoder saprot \
  --query-fasta work/test1/sequences.fasta --3di-fasta work/test1/structures/3di.fasta \
  --model /path/to/SaProt_650M_AF2 --out-npz work/test1/saprot.npz
python preprocessing/preprocess.py embeddings --encoder gearnet \
  --query-fasta work/test1/sequences.fasta --pdb-dir work/test1/structures/pdb \
  --model /path/to/mc_gearnet_edge.pth --out-npz work/test1/gearnet.npz
```

ESM-2/SaProt produce 1280-dimensional vectors; GearNet produces 3072-dimensional vectors and a structure mask. These encoder outputs are not the standardized 110-dimensional inputs used by `test.py`.

## 7. Fit and reuse transforms

Fit on the manifest-defined training subset, then reuse the saved state:

```bash
python preprocessing/preprocess.py transform fit \
  --input-csv work/train/go.csv --manifest split_manifest.csv \
  --pca-components 24 --state work/go_pca.joblib --out-npz work/train/go_pca.npz
python preprocessing/preprocess.py transform transform \
  --input-csv work/test1/go.csv --state work/go_pca.joblib --out-npz work/test1/go_pca.npz
```

PCA dimensions: GO/PPI 24, tripeptide 32. Optional `--standardize` fits a scaler on the same training rows. Do not transform the bundled NPZ features again: they are already standardized.

## Scope

The scripts prepare new inputs; they do not regenerate the reported scores end to end. Trained first-level MLP checkpoints and historical fitted PCA states are not included. Archived test set 1 GO/PPI inputs used training-feature rows matched by shared raw IDs; sequence-aligned inputs require a separate evaluation. The root test script reproduces the archived inputs.
