#!/usr/bin/env python3
"""Extract frozen ESM-2, SaProt, or GearNet representations for prepared sequence IDs."""
import argparse
from pathlib import Path

from common import read_fasta, record_run, require_qualified_ids


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--encoder', choices=['esm2', 'saprot', 'gearnet'], required=True)
    parser.add_argument('--query-fasta', type=Path, required=True)
    parser.add_argument('--model', type=Path, required=True, help='Local encoder directory or GearNet checkpoint.')
    parser.add_argument('--out-npz', type=Path, required=True)
    parser.add_argument('--3di-fasta', dest='three_di_fasta', type=Path)
    parser.add_argument('--pdb-dir', type=Path)
    parser.add_argument('--device', default='auto')
    parser.add_argument('--batch-size', type=int, default=8)
    parser.add_argument('--token-bins', type=int, default=8)
    parser.add_argument('--seed', type=int, default=2026)
    args = parser.parse_args()
    if args.encoder == 'gearnet' and args.pdb_dir is None:
        parser.error('--pdb-dir is required for GearNet.')
    import numpy as np
    import torch
    from encoder_backend import build_token_embeddings, gearnet_embeddings, make_saprot_input, set_seed
    queries = {sid: seq.upper() for sid, seq in read_fasta(args.query_fasta).items()}
    require_qualified_ids(queries)
    ids = list(queries)
    set_seed(args.seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu') if args.device == 'auto' else torch.device(args.device)
    inputs, failures = [args.query_fasta], {}
    settings = {'encoder': args.encoder, 'model': str(args.model), 'device': str(device), 'seed': args.seed}
    if args.encoder == 'gearnet':
        X, mask, failures = gearnet_embeddings(ids, args.pdb_dir, args.model, device)
        arrays = {'X': X, 'structure_mask': mask}
        inputs.append(args.model)
    else:
        text = queries
        limit = 1022 if args.encoder == 'esm2' else 2046
        if args.encoder == 'saprot':
            tokens = read_fasta(args.three_di_fasta) if args.three_di_fasta else {}
            if args.three_di_fasta:
                require_qualified_ids(tokens)
                inputs.append(args.three_di_fasta)
            if any(len(tokens.get(sid, '')) > len(seq) for sid, seq in queries.items()):
                raise ValueError('3Di sequence is longer than its corresponding amino-acid sequence.')
            text = {sid: make_saprot_input(seq, tokens.get(sid, '').lower(), '#') for sid, seq in queries.items()}
        bins, dimensions = build_token_embeddings(ids, text, args.model, args.batch_size,
                                                  limit, args.token_bins, device)
        if dimensions != 1280:
            raise ValueError('The selected ESM-2 and SaProt encoders must each produce 1280 features.')
        arrays = {'X': bins.mean(axis=1).astype(np.float32), 'token_bins': bins}
        settings.update({'max_length': limit, 'token_bins': args.token_bins, 'batch_size': args.batch_size})
        inputs.extend(path for name in ['config.json', 'model.safetensors', 'pytorch_model.bin']
                      if (path := args.model/name).is_file())
    args.out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out_npz, seq_ids=np.asarray(ids, dtype=str), **arrays)
    record_run(args.out_npz, inputs, settings, missing_or_failed=failures)
    print(f'Wrote {args.out_npz}: {arrays["X"].shape}; missing/failed structures: {len(failures)}')
    if args.encoder == 'gearnet' and failures:
        print('See the .run.json record for missing structures and extraction failures.')


if __name__ == '__main__':
    main()
