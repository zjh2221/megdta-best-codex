import math
import json
import torch
import pandas as pd
import numpy as np
import ast
from utils.graph_batcher import logger, GraphPairsBatchConstructor, load_pkl
from params import N_CHEM_NODE_FEAT, N_CHEM_EDGE_FEAT, N_PROT_EDGE_FEAT, N_PROT_NODE_FEAT


class CustomTrial:
    def __init__(self, hp):
        self.hp = hp
        self.suggest_int = self.get_from_dict
        self.suggest_float = self.get_from_dict
        self.suggest_categorical = self.get_from_dict
        self.suggest_discrete_uniform = self.get_from_dict
        self.suggest_loguniform = self.get_from_dict
        self.suggest_uniform = self.get_from_dict

    def get_from_dict(self, key, *args, **kwargs):
        try:
            param = self.hp[key]
        except KeyError:
            param = args[0]
            try:
                iter(param)
                param = param[0]
            except TypeError:
                pass
            logger.debug(f"No key {key} in hyper parameters, {param} will be used instead")

        return param


class CustomDataLoader:
    key_kwargs = {"e1_key": "ligand", "e2_key": "protein", "label_key": "label", "series_key": "series"}

    def __init__(self, df, batch_size, device, e1_key_to_graph, e2_key_to_graph, e1_key_to_fp, shuffle=False):
        self.df = df
        self.batch_size = batch_size
        self.device = device
        self.e1_key_to_fp = e1_key_to_fp
        self.shuffle = shuffle

        self.n_batches = math.ceil(self.df.shape[0] / self.batch_size)
        self.random_state = 0
        self.batch_creator = GraphPairsBatchConstructor(e1_key_to_graph, e2_key_to_graph, self.device,
                                                        e1_node_features_len=N_CHEM_NODE_FEAT,
                                                        e2_node_features_len=N_PROT_NODE_FEAT,
                                                        e1_edge_features_len=N_CHEM_EDGE_FEAT,
                                                        e2_edge_features_len=N_PROT_EDGE_FEAT)
        self.df_batches = None

    def split(self):
        if self.shuffle:
            self.df_batches = np.array_split(self.df.sample(frac=1, random_state=self.random_state), self.n_batches)
            self.random_state += 1
        else:
            self.df_batches = np.array_split(self.df, self.n_batches)

    def __iter__(self):
        self.curr_batch = 0
        self.split()
        return self

    def __next__(self):
        if self.curr_batch < self.n_batches:
            features = self.get_features(self.df_batches[self.curr_batch])
            self.curr_batch += 1
            return features
        else:
            raise StopIteration

    def get_features(self, df_batch):
        e1_graph, e2_graph = self.batch_creator.get_batch(df_batch, **self.key_kwargs)
        e1_fp = torch.from_numpy(np.vstack(df_batch[self.key_kwargs["e1_key"]].map(self.e1_key_to_fp))).type(torch.float32).to(self.device)
        series_data = np.array(df_batch[self.key_kwargs["series_key"]].tolist())
        series_tensor = torch.tensor(series_data, dtype=torch.float32).to(self.device)
        y = torch.from_numpy(np.array(df_batch[self.key_kwargs["label_key"]])).type(torch.float32).view(-1, 1).to(self.device)
        return y, {"e1_graph": e1_graph, "e2_graph": e2_graph, "e1_fp": e1_fp, "series": series_tensor}


def load_data(dataset):
    df = pd.read_csv(f"data/{dataset}/updated_full.csv")
    df['series'] = df['series'].apply(ast.literal_eval)
    maxlen = 1000
    df['series'] = list(pad_sequences(df['series'].tolist(), maxlen=maxlen))
    test_fold = json.load(open(f"data/{dataset}/folds/test_fold_setting1.txt"))
    val_folds = json.load(open(f"data/{dataset}/folds/train_fold_setting1.txt"))
    df_train = df[~ df.index.isin(test_fold)]
    df_test = df[df.index.isin(test_fold)]

    protein_to_graph = load_pkl(f"data/{dataset}/protein_to_graph.pkl")
    ligand_to_graph = load_pkl(f"data/{dataset}/ligand_to_graph.pkl")
    ligand_to_ecfp = load_pkl(f"data/{dataset}/ligand_to_ecfp.pkl")

    return df_train, df_test, val_folds, test_fold, protein_to_graph, ligand_to_graph, ligand_to_ecfp


def pad_sequences(sequences, maxlen, value=0):
    """ Pad sequences to the same length with the given value. """
    padded_array = np.full((len(sequences), maxlen), fill_value=value, dtype=int)
    for i, seq in enumerate(sequences):
        length = min(len(seq), maxlen)
        padded_array[i, :length] = seq[:length]

    return padded_array
# ===== Safe ESM2-enabled CustomDataLoader wrapper =====
# 说明：
# 1. 不重新猜测 df 的列名；
# 2. 完全复用原始 CustomDataLoader 的 key_kwargs、batch_creator 和 get_features；
# 3. 只在原始 data batch 中额外加入 "esm2" 特征。

from pathlib import Path as _Path
import pickle as _pickle
import numpy as _np
import torch as _torch

_OriginalCustomDataLoader = CustomDataLoader


class CustomDataLoader(_OriginalCustomDataLoader):
    def __init__(self, df, batch_size, device, e1_key_to_graph, e2_key_to_graph, e1_key_to_fp, shuffle=False):
        super().__init__(
            df=df,
            batch_size=batch_size,
            device=device,
            e1_key_to_graph=e1_key_to_graph,
            e2_key_to_graph=e2_key_to_graph,
            e1_key_to_fp=e1_key_to_fp,
            shuffle=shuffle
        )

        esm_path = _Path("data/davis/protein_to_esm2.pkl")
        if not esm_path.exists():
            raise FileNotFoundError(f"Cannot find ESM2 feature file: {esm_path}")

        with open(esm_path, "rb") as f:
            self.e2_key_to_esm = _pickle.load(f)

    def _lookup_esm2(self, key):
        # 优先原值，其次字符串形式，增强兼容性
        if key in self.e2_key_to_esm:
            return self.e2_key_to_esm[key]

        skey = str(key)
        if skey in self.e2_key_to_esm:
            return self.e2_key_to_esm[skey]

        raise KeyError(f"Cannot find ESM2 feature for target key: {key}")

    def get_features(self, df_batch):
        y, data = super().get_features(df_batch)

        e2_key = self.key_kwargs["e2_key"]
        esm2 = _torch.from_numpy(
            _np.vstack([self._lookup_esm2(k) for k in df_batch[e2_key]])
        ).type(_torch.float32).to(self.device)

        data["esm2"] = esm2
        return y, data


# ===== SGCF_AUG_WRAPPER_V2 =====
import os as _sgcf2_os
import hashlib as _sgcf2_hashlib

def _sgcf2_hash_to_index(text, dim):
    h = _sgcf2_hashlib.md5(str(text).encode("utf-8")).hexdigest()
    return int(h, 16) % int(dim)

def _sgcf2_rdkit():
    from rdkit import Chem
    from rdkit.Chem import BRICS
    from rdkit.Chem.Scaffolds import MurckoScaffold
    from rdkit.Chem import Fragments
    return Chem, BRICS, MurckoScaffold, Fragments

def _sgcf2_tensor_like(value):
    import torch
    import numpy as np

    if isinstance(value, torch.Tensor):
        return value.detach().clone().float(), "torch", value
    if isinstance(value, np.ndarray):
        return torch.tensor(value, dtype=torch.float32), "numpy", value
    return torch.tensor(value, dtype=torch.float32), "list", value

def _sgcf2_back_like(t, kind, old):
    if kind == "torch":
        return t.float()
    if kind == "numpy":
        return t.detach().cpu().numpy().astype(old.dtype, copy=False)
    return t.detach().cpu().numpy().tolist()

def _sgcf2_brics_items(smiles):
    Chem, BRICS, MurckoScaffold, Fragments = _sgcf2_rdkit()
    mol = Chem.MolFromSmiles(str(smiles))
    if mol is None:
        return []

    items = []
    try:
        for frag in BRICS.BRICSDecompose(mol):
            items.append("BRICS:" + str(frag))
    except Exception:
        pass

    try:
        scaffold = MurckoScaffold.MurckoScaffoldSmiles(mol=mol)
        if scaffold:
            items.append("MURCKO:" + str(scaffold))
    except Exception:
        pass

    return items

def _sgcf2_fg_items(smiles):
    Chem, BRICS, MurckoScaffold, Fragments = _sgcf2_rdkit()
    mol = Chem.MolFromSmiles(str(smiles))
    if mol is None:
        return []

    items = []
    for name in dir(Fragments):
        if not name.startswith("fr_"):
            continue
        fn = getattr(Fragments, name)
        if not callable(fn):
            continue
        try:
            c = int(fn(mol))
            if c > 0:
                for _ in range(min(c, 3)):
                    items.append("FG:" + name)
        except Exception:
            pass
    return items

def _sgcf2_augment_ecfp_one(smiles, value, mode, alpha):
    import torch

    x, kind, old = _sgcf2_tensor_like(value)
    if x.numel() == 0:
        return value

    flat = x.view(-1).float()
    dim = flat.numel()
    add = torch.zeros_like(flat)

    if mode == "brics":
        items = _sgcf2_brics_items(smiles)
    elif mode == "fg":
        items = _sgcf2_fg_items(smiles)
    else:
        items = []

    if not items:
        return value

    for item in items:
        idx = _sgcf2_hash_to_index(item, dim)
        add[idx] = 1.0

    y = torch.clamp(flat + float(alpha) * add, 0.0, 1.0)
    y = y.view_as(x)
    return _sgcf2_back_like(y, kind, old)

def _sgcf2_augment_ecfp_dict(ligand_to_ecfp):
    mode = _sgcf2_os.environ.get("DRUG_SUBSTRUCT_MODE", "none").lower().strip()
    if mode not in ["brics", "fg"]:
        return ligand_to_ecfp

    alpha = float(_sgcf2_os.environ.get("DRUG_SUBSTRUCT_ALPHA", "0.50"))

    new_dict = {}
    total, changed = 0, 0
    for smiles, value in ligand_to_ecfp.items():
        total += 1
        new_value = _sgcf2_augment_ecfp_one(smiles, value, mode, alpha)
        new_dict[smiles] = new_value
        changed += 1

    print(f"[SGCF-AUG-V2] DRUG_SUBSTRUCT_MODE={mode}, alpha={alpha}, changed={changed}/{total}")
    return new_dict

def _sgcf2_add_virtual_node(data):
    import torch

    if not hasattr(data, "x") or not hasattr(data, "edge_index"):
        return data
    if data.x is None or data.edge_index is None:
        return data
    if hasattr(data, "sgcf2_virtual_node_added") and bool(data.sgcf2_virtual_node_added):
        return data

    n = int(data.x.size(0))
    if n <= 0:
        return data

    x = data.x
    device = x.device
    v_x = x.float().mean(dim=0, keepdim=True).to(dtype=x.dtype)
    data.x = torch.cat([x, v_x], dim=0)

    v_idx = n
    src = torch.arange(n, dtype=torch.long, device=device)
    dst = torch.full((n,), v_idx, dtype=torch.long, device=device)

    add_edges = torch.cat([
        torch.stack([src, dst], dim=0),
        torch.stack([dst, src], dim=0)
    ], dim=1)

    data.edge_index = torch.cat([data.edge_index, add_edges], dim=1)

    if hasattr(data, "edge_attr") and data.edge_attr is not None:
        ea = data.edge_attr
        zeros = torch.zeros((2 * n, ea.size(-1)), dtype=ea.dtype, device=ea.device)
        data.edge_attr = torch.cat([ea, zeros], dim=0)

    data.sgcf2_virtual_node_added = True
    return data

def _sgcf2_augment_graph_dict(ligand_to_graph):
    flag = _sgcf2_os.environ.get("DRUG_VIRTUAL_NODE", "0").strip().lower()
    if flag not in ["1", "true", "yes"]:
        return ligand_to_graph

    new_dict = {}
    total, changed = 0, 0
    for smiles, graph in ligand_to_graph.items():
        total += 1
        try:
            new_dict[smiles] = _sgcf2_add_virtual_node(graph)
            changed += 1
        except Exception as e:
            print("[SGCF-AUG-V2] virtual node failed:", smiles, repr(e))
            new_dict[smiles] = graph

    print(f"[SGCF-AUG-V2] DRUG_VIRTUAL_NODE=1, changed={changed}/{total}")
    return new_dict

if "load_data" in globals():
    _sgcf2_original_load_data = load_data

    def load_data(*args, **kwargs):
        ret = _sgcf2_original_load_data(*args, **kwargs)

        if not isinstance(ret, (tuple, list)) or len(ret) < 7:
            return ret

        items = list(ret)

        # expected:
        # 0 df_train_val
        # 1 df_test
        # 2 val_folds
        # 3 test_fold
        # 4 protein_to_graph
        # 5 ligand_to_graph
        # 6 ligand_to_ecfp
        items[5] = _sgcf2_augment_graph_dict(items[5])
        items[6] = _sgcf2_augment_ecfp_dict(items[6])

        if isinstance(ret, tuple):
            return tuple(items)
        return items

    print("[SGCF-AUG-V2] load_data wrapper installed")
else:
    print("[SGCF-AUG-V2] WARNING: load_data not found when installing wrapper")
# ===== END SGCF_AUG_WRAPPER_V2 =====
