# Input preparation

These scripts prepare sequence, structural, GO, and PPI inputs and extract frozen encoder representations. They write new outputs under a directory of your choice. The root `test.py` uses the bundled standardized meta-features directly.

Use `python preprocessing/preprocess.py --help` to list the seven commands. Each command accepts `--help`. `encoders.py` contains the frozen-model backend; `go_vocabulary.json` preserves the selected GO column order.

## Environment

Use a separate Python 3.11 environment for input preparation:

```bash
python -m pip install -r preprocessing/requirements.txt
```

Encoder extraction additionally requires PyTorch and Transformers. The tested stack was PyTorch 2.10.0 and Transformers 4.48.1. GearNet also requires TorchDrug 0.2.1, torch-scatter 2.1.2, and torch-cluster 1.6.3 built for the installed PyTorch/CUDA version. Follow the [TorchDrug installation instructions](https://torchdrug.ai/docs/installation.html) and use compatible [PyG extension wheels](https://data.pyg.org/whl/). BLAST+ and Foldseek are separate command-line dependencies; the structural smoke test used Foldseek 10.941cd33.

## 1. Prepare sequences

```bash
python preprocessing/preprocess.py sequences \
  --input-csv data/test_set.csv --split test1 \
  --out-fasta work/test1/sequences.fasta
python preprocessing/preprocess.py sequences \
  --input-csv data/independent_set.csv --split test2 \
  --out-fasta work/test2/sequences.fasta
```

For the training set, supply a CSV with the same columns and use `--split train`. IDs are qualified by dataset, for example `train__P_seq_1` and `test1__P_seq_1`. These identify different records. Keep each sequence, feature row, mapping, and structure associated with its qualified ID. The published `split_manifest.csv` lists the archived training memberships and sequence hashes; training sequences must be obtained separately and checked against that manifest.

## 2. Map sequences to UniProt

Build a local Swiss-Prot BLAST database from the chosen UniProt release. Record the downloaded FASTA version and checksum. The archived study's GO vocabulary is supplied as `go_vocabulary.json` in its original column order.

```bash
makeblastdb -in /path/to/uniprot_sprot.fasta -dbtype prot -out work/swissprot
python preprocessing/preprocess.py mapping \
  --query-fasta work/test1/sequences.fasta \
  --blast-db work/swissprot --blast-tsv work/test1/blast.tsv \
  --out-csv work/test1/mapping.csv
```

Alternatively, omit `--blast-db` to parse an existing standard 12-column BLAST outfmt 6 file. The highest-bit-score hit is retained for each query; no-hit queries remain in the mapping with an empty accession. The generated run record includes the BLAST command and input checksums. Apply the same procedure separately to training and test set 2.

## 3. Obtain structures and 3Di inputs

Supply PDB files named `<qualified_seq_id>.pdb`, or enable AlphaFold DB retrieval using the UniProt mappings:

```bash
python preprocessing/preprocess.py structures \
  --query-fasta work/test1/sequences.fasta \
  --mapping-csv work/test1/mapping.csv --download-afdb \
  --pdb-dir /path/to/supplied_pdbs --out-dir work/test1/structures \
  --foldseek /path/to/foldseek
```

The script retains a complete C-alpha chain only when its amino-acid sequence exactly matches the query, saves the selected chain, and obtains its 3Di sequence using Foldseek. A homologous database hit alone is insufficient to substitute a structure. For unmatched queries, generate a target-specific model with [AlphaFold](https://github.com/google-deepmind/alphafold) or [ESMFold](https://github.com/facebookresearch/esm), place it in the supplied PDB directory, and rerun. For sequences exceeding a predictor's supported length, obtain a suitable complete model externally; this script does not silently truncate structural inputs.

Outputs are `pdb/`, `3di.fasta`, and `structures.csv`. Missing or failed structural tokens are `#`, not fabricated 3Di states. `--require-all` fails if structures remain unavailable; `--skip-3di` prepares PDB chains only. The structure report records sources, chain IDs, and PDB checksums. Its B-factor column should be interpreted as pLDDT only for models whose B-factors encode confidence. Foldseek descriptor handling follows the [SaProt utility interface](https://github.com/westlake-repl/SaProt/blob/main/utils/foldseek_util.py).

## 4. Prepare GO vectors

Use the supplied vocabulary for both training and evaluation:

```bash
python preprocessing/preprocess.py go \
  --mapping-csv work/test1/mapping.csv \
  --vocabulary preprocessing/go_vocabulary.json \
  --cache-json work/test1/go_responses.json --out-csv work/test1/go.csv
```

GO annotations are queried through UniProt without an evidence-code filter. Queries with no retained terms receive zero vectors. Responses, available release headers, and execution timestamps are saved. Existing caches can be reused with `--offline`. To define a new vocabulary for a new experiment, use `--fit-vocabulary --vocabulary work/go_vocabulary.json` on **training mappings only**, then reuse that vocabulary for all evaluation sets. Live database annotations can change; preserve response caches for a fixed preparation run.

## 5. Prepare PPI vectors

Fit a reference network and Node2Vec embedding using training mappings:

```bash
python preprocessing/preprocess.py ppi fit \
  --mapping-csv work/train/mapping.csv --cache-json work/ppi_responses.json \
  --graph-csv work/ppi_graph.csv --node-vectors work/ppi_nodes.csv \
  --out-csv work/train/ppi.csv
python preprocessing/preprocess.py ppi transform \
  --mapping-csv work/test1/mapping.csv --cache-json work/ppi_responses.json \
  --node-vectors work/ppi_nodes.csv --out-csv work/test1/ppi.csv
```

Defaults are STRING 12.0, score 400, 64 dimensions, walk length 12, 30 walks per node, window 8, and seed 2026. The version-specific URL is configurable. All returned reference nodes are retained, and the graph is saved. During transformation, mapped reference vectors are reused; otherwise, available one-hop neighbor vectors are averaged. Unavailable embeddings become zero vectors. Evaluation transformation does not refit Node2Vec or use evaluation labels. Use `--workers 1` for deterministic single-worker embedding fitting. See the [STRING API documentation](https://string-db.org/help/api/) for the endpoints and versioned URLs.

## 6. Extract frozen representations

Download the selected [ESM-2](https://huggingface.co/facebook/esm2_t33_650M_UR50D), [SaProt](https://huggingface.co/westlake-repl/SaProt_650M_AF2), and [MC-GearNet checkpoint](https://github.com/DeepGraphLearning/GearNet), then provide their local paths:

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

ESM-2 and SaProt return 1280-dimensional vectors using the selected eight-bin pooling. Their tokenizer limits are 1022 and 2046 including special tokens. GearNet returns 3072-dimensional graph embeddings and a structure mask; unavailable structures receive a zero vector and mask 0. If atom-level parsing fails because of side-chain valence, the residue graph is constructed from the same C-alpha trace. Output NPZ files contain qualified `seq_ids`. These are encoder representations, rather than the 110-dimensional standardized inputs expected by `test.py`.

## 7. Fit and reuse feature transforms

Fit PCA on a manifest-defined training subset and save its state:

```bash
python preprocessing/preprocess.py transform fit \
  --input-csv work/train/go.csv --manifest split_manifest.csv \
  --pca-components 24 --state work/go_pca.joblib --out-npz work/train/go_pca.npz
python preprocessing/preprocess.py transform transform \
  --input-csv work/test1/go.csv --state work/go_pca.joblib --out-npz work/test1/go_pca.npz
```

The selected dimensions are 24 for GO and PPI and 32 for tripeptide frequencies. `--standardize` additionally fits a StandardScaler on the same training rows; for the full meta-classifier, scaling follows concatenation of all 110 raw meta-features. Transform mode reuses the fitted state without fitting on evaluation data. Load only locally generated joblib states. **Do not apply these transforms again to the bundled `features/test_set*.npz` files**, which are already standardized.

## Scope

The frozen encoder routines were extracted from the study code; the resource interfaces were made portable and use qualified IDs. The archived test set 1 GO/PPI blocks used a shared raw-ID lookup into training feature tables, so regenerated sequence-aligned inputs require a separate evaluation. The provided test script reproduces the archived inputs. Trained first-level MLP checkpoints and the historical fitted PCA states are not included; the preprocessing tools alone therefore do not establish end-to-end reproduction from new raw sequences to the reported scores.
