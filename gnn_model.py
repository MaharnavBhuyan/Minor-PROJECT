import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


try:
    from torch_geometric.nn import GATv2Conv
    from torch_geometric.data import Data
    HAS_PYG = True
except ImportError:
    HAS_PYG = False
    print("[gnn_model] torch_geometric not found — using fallback MLP mode.")
    print("[gnn_model] Install with: pip install torch-geometric")


# ══════════════════════════════════════════════════════════════════════════════
# Node feature encoder
# Input per object: [cx_norm, cy_norm, vx_norm, vy_norm, w_norm, h_norm,
#                    class_0, class_1, class_2]  →  9-dim → 64-dim embedding
# ══════════════════════════════════════════════════════════════════════════════
class NodeEncoder(nn.Module):
    def __init__(self, in_dim=9, hidden=64):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden)
        )

    def forward(self, x):
        return self.mlp(x)


# ══════════════════════════════════════════════════════════════════════════════
# GNN using Graph Attention Network v2 (GATv2)
# Each node aggregates from k-nearest neighbors, weighted by attention.
# Edge features: [norm_dist, rel_vx, rel_vy, approach_angle]
# ══════════════════════════════════════════════════════════════════════════════
class TrafficGNN(nn.Module):
    def __init__(self, node_dim=64, edge_dim=4, heads=4):
        super().__init__()
        if not HAS_PYG:
            # Fallback: simple MLP that ignores graph structure
            self.fallback = nn.Sequential(
                nn.Linear(node_dim, node_dim),
                nn.ReLU(),
                nn.LayerNorm(node_dim)
            )
        else:
            self.conv1 = GATv2Conv(node_dim, 32, heads=heads,
                                   edge_dim=edge_dim, concat=True)
            self.conv2 = GATv2Conv(32 * heads, 64, heads=1,
                                   edge_dim=edge_dim, concat=False)
            self.norm1 = nn.LayerNorm(32 * heads)
            self.norm2 = nn.LayerNorm(64)

    def forward(self, x, edge_index=None, edge_attr=None):
        if not HAS_PYG:
            return self.fallback(x)
        x = self.norm1(F.elu(self.conv1(x, edge_index, edge_attr)))
        x = self.norm2(F.elu(self.conv2(x, edge_index, edge_attr)))
        return x   # [N, 64]


# ══════════════════════════════════════════════════════════════════════════════
# Temporal Transformer
# Receives T=16 scene-level vectors (one per frame snapshot).
# Self-attention learns temporal patterns that precede collisions.
# ══════════════════════════════════════════════════════════════════════════════
class TemporalTransformer(nn.Module):
    def __init__(self, d_model=64, nhead=4, num_layers=2, seq_len=16):
        super().__init__()
        self.pos_embed = nn.Embedding(seq_len, d_model)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead,
            dim_feedforward=128, dropout=0.1,
            batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer,
                                                  num_layers=num_layers)
        self.seq_len = seq_len

    def forward(self, x):
        # x: [1, T, d_model]
        T = x.shape[1]
        pos = torch.arange(T, device=x.device)
        x = x + self.pos_embed(pos)
        out = self.transformer(x)
        return out[:, -1, :]   # [1, 64] — summary of recent history


# ══════════════════════════════════════════════════════════════════════════════
# Per-pair risk head
# Concatenates two node embeddings + temporal context → risk score 0-1
# ══════════════════════════════════════════════════════════════════════════════
class RiskHead(nn.Module):
    def __init__(self, d_model=64):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(d_model * 3, 128),   # hi + hj + temporal_context
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
            nn.Sigmoid()
        )

    def forward(self, hi, hj, context):
        # hi, hj: [64]  context: [64]
        pair = torch.cat([hi, hj, context], dim=-1)
        return self.mlp(pair).squeeze(-1)


# ══════════════════════════════════════════════════════════════════════════════
# Full model
# ══════════════════════════════════════════════════════════════════════════════
class AccidentRiskModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.node_enc  = NodeEncoder()
        self.gnn       = TrafficGNN()
        self.temporal  = TemporalTransformer()
        self.risk_head = RiskHead()

    def forward(self, graph_seq, pair_indices):
        """
        graph_seq    : list of T graph dicts or Data objects (one per frame)
        pair_indices : list of (i, j) tuples to score in latest frame
        Returns      : tensor of shape [P] with risk scores 0-1
        """
        scene_embeds = []
        for g in graph_seq:
            x, edge_index, edge_attr = _unpack_graph(g)
            node_feat  = self.node_enc(x)
            node_embed = self.gnn(node_feat, edge_index, edge_attr)
            scene_embeds.append(node_embed.mean(dim=0))   # scene vector

        seq     = torch.stack(scene_embeds).unsqueeze(0)  # [1, T, 64]
        context = self.temporal(seq).squeeze(0)            # [64]

        # Final frame node embeddings
        x, edge_index, edge_attr = _unpack_graph(graph_seq[-1])
        final_nodes = self.node_enc(x)
        final_embed = self.gnn(final_nodes, edge_index, edge_attr)
        # Inject temporal context
        final_embed = final_embed + context.unsqueeze(0)

        scores = []
        for (i, j) in pair_indices:
            s = self.risk_head(final_embed[i], final_embed[j], context)
            scores.append(s)

        return torch.stack(scores)


# ══════════════════════════════════════════════════════════════════════════════
# Graph builder
# objects: list of (track_id, cx, cy, vx, vy, w, h, class_id)
# Returns a dict with keys: x, edge_index, edge_attr  (always works)
# Also returns torch_geometric Data if HAS_PYG
# ══════════════════════════════════════════════════════════════════════════════
def build_graph(objects, frame_w, frame_h, k_neighbors=5):
    if len(objects) == 0:
        return None

    N = len(objects)
    node_feats = []
    for (_, cx, cy, vx, vy, w, h, cls) in objects:
        class_oh = [0.0, 0.0, 0.0]
        class_oh[min(int(cls), 2)] = 1.0
        node_feats.append([
            cx / frame_w,
            cy / frame_h,
            np.clip(vx / 30.0, -1, 1),
            np.clip(vy / 30.0, -1, 1),
            w  / frame_w,
            h  / frame_h,
            *class_oh
        ])

    x = torch.tensor(node_feats, dtype=torch.float)

    src, dst, edge_feats = [], [], []
    for i in range(N):
        _, cx1, cy1, vx1, vy1, _, _, _ = objects[i]
        dists = []
        for j in range(N):
            if i == j:
                continue
            _, cx2, cy2, _, _, _, _, _ = objects[j]
            dist = np.hypot(cx2 - cx1, cy2 - cy1)
            dists.append((dist, j))
        dists.sort()

        for dist, j in dists[:k_neighbors]:
            _, cx2, cy2, vx2, vy2, _, _, _ = objects[j]
            rel_vx  = vx1 - vx2
            rel_vy  = vy1 - vy2
            angle   = np.arctan2(cy2 - cy1, cx2 - cx1) / np.pi
            src.append(i); dst.append(j)
            edge_feats.append([
                dist / max(frame_w, frame_h),
                np.clip(rel_vx / 30.0, -1, 1),
                np.clip(rel_vy / 30.0, -1, 1),
                angle
            ])

    if len(src) == 0:
        return None

    edge_index = torch.tensor([src, dst], dtype=torch.long)
    edge_attr  = torch.tensor(edge_feats, dtype=torch.float)

    if HAS_PYG:
        return Data(x=x, edge_index=edge_index, edge_attr=edge_attr)
    else:
        return {"x": x, "edge_index": edge_index, "edge_attr": edge_attr}


# ── Helper to unpack both Data and plain dict ──────────────────────────────
def _unpack_graph(g):
    if HAS_PYG and isinstance(g, Data):
        return g.x, g.edge_index, g.edge_attr
    return g["x"], g["edge_index"], g["edge_attr"]
