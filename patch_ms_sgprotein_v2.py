from pathlib import Path
import shutil

models_path = Path("models.py")
graph_loader_path = Path("graph_loader.py")
test_path = Path("test.py")

mtext = models_path.read_text(encoding="utf-8")
gtext = graph_loader_path.read_text(encoding="utf-8")
ttext = test_path.read_text(encoding="utf-8")

insert_before = "\n\nclass Graph:\n    pass"

ms_sg_class = r'''

class MSSGProteinEncoder(nn.Module):
    """
    MEGDTA-MS-SGProtein:
    Multi-Scale PFE + ESM2-150M + Structure-Guided PFF.
    """

    def __init__(self, vocab_size=32, seq_embed_dim=128, esm_dim=640, graph_dim=1024, hidden_dim=1024, output_dim=1024, dropout=0.15):
        super(MSSGProteinEncoder, self).__init__()

        self.embedding = nn.Embedding(vocab_size, seq_embed_dim, padding_idx=0)

        self.conv3 = nn.Sequential(nn.Conv1d(seq_embed_dim, 256, 3, padding=1), nn.BatchNorm1d(256), nn.ReLU(inplace=False))
        self.conv5 = nn.Sequential(nn.Conv1d(seq_embed_dim, 256, 5, padding=2), nn.BatchNorm1d(256), nn.ReLU(inplace=False))
        self.conv7 = nn.Sequential(nn.Conv1d(seq_embed_dim, 256, 7, padding=3), nn.BatchNorm1d(256), nn.ReLU(inplace=False))
        self.dilated_conv = nn.Sequential(nn.Conv1d(seq_embed_dim, 256, 3, padding=2, dilation=2), nn.BatchNorm1d(256), nn.ReLU(inplace=False))

        self.seq_proj = nn.Sequential(
            nn.Linear(256 * 4 * 2, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(inplace=False),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, output_dim),
            nn.ReLU(inplace=False)
        )

        self.esm_proj = nn.Sequential(
            nn.LayerNorm(esm_dim),
            nn.Linear(esm_dim, hidden_dim),
            nn.ReLU(inplace=False),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, output_dim),
            nn.ReLU(inplace=False)
        )

        self.graph_proj = nn.Sequential(
            nn.LayerNorm(graph_dim),
            nn.Linear(graph_dim, output_dim),
            nn.ReLU(inplace=False)
        )

        self.structure_gate = nn.Sequential(
            nn.Linear(output_dim * 5, output_dim),
            nn.ReLU(inplace=False),
            nn.Dropout(dropout),
            nn.Linear(output_dim, 3)
        )

        self.refine = nn.Sequential(
            nn.Linear(output_dim * 4, output_dim),
            nn.LayerNorm(output_dim),
            nn.ReLU(inplace=False),
            nn.Dropout(dropout),
            nn.Linear(output_dim, output_dim),
            nn.ReLU(inplace=False)
        )

        self.alpha = nn.Parameter(torch.tensor(0.2))
        self.out_norm = nn.LayerNorm(output_dim)
        self.dropout = nn.Dropout(dropout)

    def _pool_branch(self, x):
        max_pool = torch.max(x, dim=-1).values
        avg_pool = torch.mean(x, dim=-1)
        return torch.cat([max_pool, avg_pool], dim=-1)

    def forward(self, seq_tokens, esm2_features, prot_graph_features):
        if seq_tokens.dim() == 3:
            seq_tokens = seq_tokens.squeeze(-1)

        seq_tokens = seq_tokens.long().clamp(min=0, max=31)

        emb = self.embedding(seq_tokens)
        emb = emb.transpose(1, 2).contiguous()

        b3 = self._pool_branch(self.conv3(emb))
        b5 = self._pool_branch(self.conv5(emb))
        b7 = self._pool_branch(self.conv7(emb))
        bd = self._pool_branch(self.dilated_conv(emb))

        seq_feature = torch.cat([b3, b5, b7, bd], dim=-1)
        seq_feature = self.seq_proj(seq_feature)

        esm_feature = self.esm_proj(esm2_features)
        graph_feature = self.graph_proj(prot_graph_features)

        gate_input = torch.cat(
            [
                seq_feature,
                esm_feature,
                graph_feature,
                torch.abs(seq_feature - esm_feature),
                torch.abs(esm_feature - graph_feature)
            ],
            dim=-1
        )

        weights = torch.softmax(self.structure_gate(gate_input), dim=-1)
        fused = (
            weights[:, 0:1] * seq_feature +
            weights[:, 1:2] * esm_feature +
            weights[:, 2:3] * graph_feature
        )

        refine_input = torch.cat([fused, seq_feature, esm_feature, fused * graph_feature], dim=-1)
        refined = self.refine(refine_input)

        out = self.out_norm(fused + self.alpha * refined)
        out = self.dropout(out)
        return out
'''

if "class MSSGProteinEncoder" not in mtext:
    mtext = mtext.replace(insert_before, ms_sg_class + insert_before, 1)

old_def = "self.protein_lstm = ProteinLSTM(input_size=1, hidden_size=512, num_layers=2, output_size=1024)"
new_def = "self.protein_ms_sg = MSSGProteinEncoder(vocab_size=32, seq_embed_dim=128, esm_dim=640, graph_dim=1024, hidden_dim=1024, output_dim=1024, dropout=0.15)"
mtext = mtext.replace(old_def, new_def, 1)

old_forward = "lstm_output = self.protein_lstm(proteins_series)"
new_forward = '''esm2_features = data.get("esm2", None)
        if esm2_features is None:
            raise RuntimeError("ESM-2 features not found in batch.")
        lstm_output = self.protein_ms_sg(proteins_series, esm2_features, prot_graph_out)'''
mtext = mtext.replace(old_forward, new_forward, 1)

override_loader = r'''

# ===== ESM2-enabled CustomDataLoader override =====
from pathlib import Path as _Path
import pickle as _pickle
import math as _math
import numpy as _np
import torch as _torch

class CustomDataLoader:
    def __init__(self, df, batch_size, device, e1_key_to_graph, e2_key_to_graph, e1_key_to_fp, shuffle=False):
        self.df = df
        self.batch_size = batch_size
        self.device = device
        self.e1_key_to_fp = e1_key_to_fp
        self.shuffle = shuffle
        self.random_state = 0
        self.n_batches = _math.ceil(self.df.shape[0] / self.batch_size)

        self.key_kwargs = {
            "e1_key": "compound_id",
            "e2_key": "target_id",
            "label_key": "affinity",
            "series_key": "target_sequence",
            "e1_gen_edge_features": True,
            "e2_gen_edge_features": True,
        }

        if "drug" in self.df.columns:
            self.key_kwargs["e1_key"] = "drug"
        if "protein" in self.df.columns:
            self.key_kwargs["e2_key"] = "protein"
        if "target" in self.df.columns:
            self.key_kwargs["e2_key"] = "target"
        if "sequence" in self.df.columns:
            self.key_kwargs["series_key"] = "sequence"
        if "y" in self.df.columns:
            self.key_kwargs["label_key"] = "y"

        for c in self.df.columns:
            lc = c.lower()
            if lc in ["compound_id", "compound", "drug", "smiles"]:
                self.key_kwargs["e1_key"] = c
            if lc in ["target_id", "target", "protein", "protein_id"]:
                self.key_kwargs["e2_key"] = c
            if lc in ["target_sequence", "sequence", "protein_sequence", "seq"]:
                self.key_kwargs["series_key"] = c
            if lc in ["affinity", "label", "y"]:
                self.key_kwargs["label_key"] = c

        self.batch_creator = GraphPairsBatchConstructor(
            e1_key_to_graph,
            e2_key_to_graph,
            self.device,
            e1_gen_edge_features=True,
            e2_gen_edge_features=True
        )

        esm_path = _Path("data/davis/protein_to_esm2.pkl")
        if not esm_path.exists():
            raise FileNotFoundError(f"Cannot find {esm_path}")
        with open(esm_path, "rb") as f:
            self.e2_key_to_esm = _pickle.load(f)

        self.df_batches = None
        self.curr_batch = 0

    def __iter__(self):
        if self.shuffle:
            self.df_batches = _np.array_split(self.df.sample(frac=1, random_state=self.random_state), self.n_batches)
        else:
            self.df_batches = _np.array_split(self.df, self.n_batches)
        self.curr_batch = 0
        return self

    def __next__(self):
        if self.curr_batch < self.n_batches:
            features = self.get_features(self.df_batches[self.curr_batch])
            self.curr_batch += 1
            return features
        raise StopIteration

    def __len__(self):
        return self.n_batches

    def get_features(self, df_batch):
        df_batch = df_batch.reset_index(drop=True)

        e1_graph, e2_graph = self.batch_creator.get_batch(df_batch, **self.key_kwargs)

        e1_fp = _torch.from_numpy(
            _np.vstack(df_batch[self.key_kwargs["e1_key"]].map(self.e1_key_to_fp))
        ).type(_torch.float32).to(self.device)

        series_data = _np.array(df_batch[self.key_kwargs["series_key"]].tolist())
        series_data = _torch.from_numpy(series_data).type(_torch.float32).to(self.device)

        esm2 = _torch.from_numpy(
            _np.vstack([self.e2_key_to_esm[str(k)] for k in df_batch[self.key_kwargs["e2_key"]]])
        ).type(_torch.float32).to(self.device)

        y = _torch.from_numpy(
            _np.array(df_batch[self.key_kwargs["label_key"]])
        ).type(_torch.float32).view(-1, 1).to(self.device)

        data = {
            "e1_graph": e1_graph,
            "e2_graph": e2_graph,
            "e1_fp": e1_fp,
            "series": series_data,
            "esm2": esm2,
        }

        return y, data
'''

gtext = gtext + override_loader
ttext = ttext.replace("epochs = 800", "epochs = 100")

shutil.copyfile(models_path, models_path.with_suffix(".py.bak_ms_sgprotein_v2"))
shutil.copyfile(graph_loader_path, graph_loader_path.with_suffix(".py.bak_ms_sgprotein_v2"))
shutil.copyfile(test_path, test_path.with_suffix(".py.bak_ms_sgprotein_v2"))

models_path.write_text(mtext, encoding="utf-8")
graph_loader_path.write_text(gtext, encoding="utf-8")
test_path.write_text(ttext, encoding="utf-8")

print("Done: MS-SGProtein v2 patch applied.")
