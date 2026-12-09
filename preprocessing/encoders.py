"""Frozen encoder routines extracted from the study preprocessing code."""
from __future__ import annotations
import importlib.util
import random
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import numpy as np
import torch
import torch.nn.functional as F
from transformers import EsmModel, EsmTokenizer

def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def make_saprot_input(seq: str, three_di: str, missing_token: str) -> str:
    out: List[str] = []
    for i, aa in enumerate(seq):
        sa = three_di[i] if i < len(three_di) else missing_token
        out.append(aa)
        out.append(sa)
    return "".join(out)

@torch.no_grad()
def build_token_embeddings(
    seq_ids: List[str],
    text_map: Dict[str, str],
    model_path: Path,
    batch_size: int,
    max_length: int,
    token_bins: int,
    device: torch.device,
) -> Tuple[np.ndarray, int]:
    tokenizer = EsmTokenizer.from_pretrained(str(model_path))
    model = EsmModel.from_pretrained(str(model_path), add_pooling_layer=False).to(device)
    model.eval()
    for p in model.parameters():
        p.requires_grad = False

    dim: Optional[int] = None
    out_buf: Optional[np.ndarray] = None

    for i in range(0, len(seq_ids), batch_size):
        chunk = seq_ids[i : i + batch_size]
        texts = [text_map[sid] for sid in chunk]
        toks = tokenizer(
            texts,
            add_special_tokens=True,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )
        attn = toks["attention_mask"]
        toks = {k: v.to(device) for k, v in toks.items()}
        hs = model(**toks).last_hidden_state
        hs_cpu = hs.detach().cpu()
        attn_cpu = attn.detach().cpu()

        if dim is None:
            dim = int(hs_cpu.shape[-1])
            out_buf = np.zeros((len(seq_ids), token_bins, dim), dtype=np.float16)

        assert out_buf is not None and dim is not None
        for j in range(hs_cpu.shape[0]):
            valid = int(attn_cpu[j].sum().item())
            l0 = 1
            r0 = max(l0 + 1, valid - 1)
            token_h = hs_cpu[j, l0:r0, :]
            if token_h.shape[0] == 0:
                token_h = hs_cpu[j, :1, :]
            pooled = F.adaptive_avg_pool1d(token_h.T.unsqueeze(0), token_bins).squeeze(0).T
            out_buf[i + j] = pooled.numpy().astype(np.float16)

        if device.type == "cuda":
            torch.cuda.empty_cache()

    assert out_buf is not None and dim is not None
    return out_buf, dim

def load_torchdrug_gearnet_class():
    import torchdrug

    # 避免 torchdrug.models.__init__ 触发 ESM/torchvision 导入冲突
    gm_path = Path(torchdrug.__file__).resolve().parent / "models" / "gearnet.py"
    spec = importlib.util.spec_from_file_location("td_gearnet_module", gm_path)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod.GeometryAwareRelationalGraphNeuralNetwork

def patch_sparse_coo_fallback() -> None:
    import torchdrug.layers.conv as td_conv
    import torchdrug.utils as td_utils

    # 绕开 torchdrug 的 C++ JIT 扩展（当前环境会在 crypt.h 上失败）
    def _safe_sparse(indices: torch.Tensor, values: torch.Tensor, size: Tuple[int, int]) -> torch.Tensor:
        return torch.sparse_coo_tensor(indices, values, size)

    td_utils.sparse_coo_tensor = _safe_sparse
    td_conv.utils.sparse_coo_tensor = _safe_sparse


@torch.no_grad()
def gearnet_embeddings(ids, pdb_dir, checkpoint, device):
    import tempfile
    from torchdrug import data, layers, transforms
    patch_sparse_coo_fallback()
    GearNet = load_torchdrug_gearnet_class()
    model = GearNet(input_dim=21, hidden_dims=[512] * 6, batch_norm=True,
                    concat_hidden=True, short_cut=True, readout='sum', num_relation=7,
                    edge_input_dim=59, num_angle_bin=8).to(device)
    state = torch.load(checkpoint, map_location='cpu', weights_only=True)
    incompatible = model.load_state_dict(state, strict=False)
    if incompatible.missing_keys or incompatible.unexpected_keys:
        raise ValueError(f'GearNet checkpoint does not match the selected architecture: {incompatible}')
    model.eval()
    graph_builder = layers.GraphConstruction(
        node_layers=[layers.geometry.AlphaCarbonNode()],
        edge_layers=[layers.geometry.SequentialEdge(max_distance=2),
                     layers.geometry.SpatialEdge(radius=10.0, min_distance=5),
                     layers.geometry.KNNEdge(k=10, min_distance=5)], edge_feature='gearnet')
    output = np.zeros((len(ids), 3072), dtype=np.float32)
    mask = np.zeros(len(ids), dtype=np.float32)
    failures = {}
    for index, sid in enumerate(ids):
        path = pdb_dir/f'{sid}.pdb'
        if not path.is_file():
            failures[sid] = 'PDB file unavailable.'
            continue
        try:
            try:
                protein = data.Protein.from_pdb(str(path), atom_feature=None, bond_feature=None, residue_feature='default')
            except ValueError:
                # The selected graph uses C-alpha geometry; invalid side-chain valence
                # need not discard an otherwise usable residue trace.
                ca_lines = [line for line in path.read_text().splitlines()
                            if line.startswith(('ATOM  ', 'HETATM')) and line[12:16].strip() == 'CA']
                if not ca_lines:
                    raise ValueError('No C-alpha atoms are available.')
                with tempfile.TemporaryDirectory(prefix='afp_gearnet_ca_') as temporary:
                    ca_path = Path(temporary)/'chain.pdb'
                    ca_path.write_text('\n'.join(ca_lines) + '\nEND\n')
                    protein = data.Protein.from_pdb(str(ca_path), atom_feature=None, bond_feature=None, residue_feature='default')
            packed = data.Protein.pack([protein])
            packed = transforms.ProteinView(view='residue')({'graph': packed})['graph']
            graph = graph_builder(packed).to(device)
            values = model(graph, graph.node_feature.float())['graph_feature']
            vector = values.detach().cpu().numpy().astype(np.float32).reshape(-1)
            if vector.shape != (3072,) or not np.isfinite(vector).all():
                raise ValueError('Expected a finite 3072-dimensional GearNet embedding.')
            output[index], mask[index] = vector, 1
        except Exception as error:
            failures[sid] = f'{type(error).__name__}: {error}'
    return output, mask, failures
