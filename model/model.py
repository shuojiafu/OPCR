"""
Modified OPCR Model with R-GCN and GATv2-style Edge Features

CHANGES FROM ORIGINAL opcr.py:
================================

1. CHANGE #1 (Lines 20-22, 43-46): Replaced GraphConv with RGCNConv in SpatialAttention
   - Original: self.gnns = nn.ModuleList([GraphConv(hidden_dim, hidden_dim, aggr='mean')] * num_layers)
   - New: self.gnns = nn.ModuleList([RGCNConv(hidden_dim, hidden_dim, num_relations=num_edge_types)] * num_layers)
   - Now uses edge_type parameter in forward pass

2. CHANGE #2 (Lines 27-32): Added node-type-specific weight matrices for spatial attention
   - Original: Single weight matrices for q_lin, k_lin, v_lin
   - New: Multiple weight matrices based on num_node_types (self.q_lins, self.k_lins, self.v_lins as ModuleList)

3. CHANGE #3 (Lines 75-91): Modified compute_A to use node-type-specific weights
   - Original: Single linear transformations
   - New: Select appropriate linear layer based on node_type for each node

4. CHANGE #4 (Lines 138-142): Added node-type-specific weight matrices for temporal attention
   - Original: Single weight matrices
   - New: Multiple weight matrices based on num_node_types

5. CHANGE #5 (Lines 168-183): Modified temporal compute_A to use node-type-specific weights
   - Original: Single linear transformations
   - New: Select appropriate linear layer based on node_type

6. CHANGE #6 (Lines 207-288): Replaced SimpleConv with custom EdgeGATv2Conv in PropagationLayer
   - Original: self.gnn = SimpleConv(aggr="mean")
   - New: Custom EdgeGATv2Conv that incorporates (node, edge, node) features with R-GCN style edge type handling
   - Uses GATv2 attention mechanism with edge features

7. CHANGE #7 (Lines 300-306): Updated Model forward pass to pass edge_type and node_type
   - Added edge_type and node_type parameters throughout the forward pass
"""

import torch
import numpy as np
from torch import nn
import torch.nn.functional as F
from torch_geometric.nn import RGCNConv  # CHANGE #1: Import RGCNConv instead of GraphConv
from torch_geometric.utils import softmax
from .layers import PositionalEmbedding


class SpatialAttention(nn.Module):

    def __init__(self, num_nodes, in_len, hidden_dim, num_layers, num_edge_types, num_node_types, dropout):
        # CHANGE #1: Added num_edge_types and num_node_types parameters

        super(SpatialAttention, self).__init__()

        self.in_lin = nn.Linear(in_len*hidden_dim, hidden_dim)

        self.node_embedding = nn.Embedding(num_nodes, hidden_dim)

        # CHANGE #1: Replace GraphConv with RGCNConv to handle edge types
        self.gnns = nn.ModuleList([
            RGCNConv(hidden_dim, hidden_dim, num_relations=num_edge_types)
            for _ in range(num_layers)
        ])

        # CHANGE #2: Node-type-specific attention weight matrices for spatial attention
        self.num_node_types = num_node_types
        self.q_lins = nn.ModuleList([nn.Linear(hidden_dim, hidden_dim) for _ in range(num_node_types)])
        self.k_lins = nn.ModuleList([nn.Linear(hidden_dim, hidden_dim) for _ in range(num_node_types)])
        self.v_lins = nn.ModuleList([nn.Linear(hidden_dim, hidden_dim) for _ in range(num_node_types)])

        self.dropout = nn.Dropout(dropout)

        self.out_lin = nn.Linear(hidden_dim, in_len*hidden_dim)

    def add_pos_embedding(self, xf, nf, edge_index, edge_type):
        # CHANGE #1: Added edge_type parameter for R-GCN

        B, N, T, _ = xf.shape

        xf = xf.reshape(B, N, -1)   # (B, N, T, F) -> (B, N, -1)
        xf = self.in_lin(xf)    # (B, N, -1) -> (B, N, F)
        xf = F.gelu(xf)

        # CHANGE #1: Use R-GCN with edge types for spatial embedding
        nf = self.node_embedding(nf)    # (N, F)
        for gnn in self.gnns:
            nf = gnn(nf, edge_index, edge_type)  # Pass edge_type to R-GCN
            nf = F.gelu(nf)

        return xf, nf

    def get_mask(self, mask):

        B, N, T, _ = mask.shape   # (B, N, T, F)

        # compute spatial masking #
        s_masking = torch.all(mask.reshape(B, N, -1), dim=-1)   # (B, N, T, F) -> (B, N, -1) -> (B, N)
        s_masking = s_masking.unsqueeze(1).repeat(1, N, 1)     # (B, N) -> (B, 1, N) -> (B, N, N)

        return s_masking

    def compute_conf(self, scores, s_masking):

        # (B, N, N)
        conf_scores = scores.clone().detach()

        all_scores = torch.softmax(conf_scores, dim=-1)
        all_scores = all_scores * s_masking     # missing confidence

        conf = 1-torch.sum(all_scores, dim=-1)      # (B, N)

        return conf

    def compute_A(self, xf, nf, mask, node_type):
        # CHANGE #3: Added node_type parameter to use node-type-specific weights

        B, N, _ = xf.shape

        # CHANGE #3: Compute spatial attention with node-type-specific weights
        # For each node, use the corresponding weight matrix based on its type
        q = torch.zeros_like(nf)  # (N, F)
        k = torch.zeros_like(nf)
        v = torch.zeros_like(xf)  # (B, N, F)

        for node_type_idx in range(self.num_node_types):
            # Create mask for nodes of this type
            type_mask = (node_type == node_type_idx)  # (N,)
            if type_mask.any():
                # Apply type-specific transformations
                q[type_mask] = self.q_lins[node_type_idx](nf[type_mask])
                k[type_mask] = self.k_lins[node_type_idx](nf[type_mask])
                v[:, type_mask] = self.v_lins[node_type_idx](xf[:, type_mask])

        D = q.shape[-1]
        scale = 1. / np.sqrt(D)

        scores = torch.mm(q, k.transpose(0, 1))    # (N, N)
        scores = scale * scores

        scores = scores.unsqueeze(0).repeat(B, 1, 1)    # (N, N) -> (1, N, N) -> (B, N, N)
        s_masking = self.get_mask(mask)

        conf = self.compute_conf(scores, s_masking)

        scores = scores.masked_fill_(s_masking, -np.inf)

        # compute attention & value matrix #
        A = self.dropout(torch.softmax(scores, dim=-1))
        A = A.nan_to_num(0)

        rec = torch.bmm(A, v)   # (B, N, N) * (B, N, F) -> (B, N, F)

        return rec, conf

    def forward(self,
                node_embed: torch.Tensor,     # (N, F)
                xf: torch.Tensor,        # (B, N, T, F)
                edge_index: torch.Tensor,   # (2, E)
                edge_type: torch.Tensor,  # (E,) - CHANGE #1: Added edge_type
                node_type: torch.Tensor,  # (N,) - CHANGE #2: Added node_type
                mask: torch.Tensor    # (B, N, T, F) True=missing
    ):
        B, N, T, _ = xf.shape

        # CHANGE #1: Pass edge_type to add_pos_embedding
        xf, nf = self.add_pos_embedding(xf=xf, nf=node_embed, edge_index=edge_index, edge_type=edge_type)

        # CHANGE #3: Pass node_type to compute_A
        rec, conf = self.compute_A(xf=xf, nf=nf, mask=mask, node_type=node_type)

        rec = self.out_lin(rec)    # (B, N, F) -> (B, N, T*F)
        rec = rec.reshape(B, N, T, -1)  # (B, N, T*F) -> (B, N, T, F)

        return rec, conf


class TemporalAttention(nn.Module):

    def __init__(self, hidden_dim, time_dim, num_nodes, num_node_types, dropout=0):
        # CHANGE #4: Added num_node_types parameter

        super(TemporalAttention, self).__init__()

        self.in_lin = nn.Linear(hidden_dim*3, hidden_dim)

        self.pos_embedding = PositionalEmbedding(d_model=hidden_dim)
        self.time_embedding = nn.Linear(time_dim, hidden_dim)
        self.node_embedding = nn.Embedding(num_nodes, hidden_dim)

        # CHANGE #4: Node-type-specific attention weight matrices for temporal attention
        self.num_node_types = num_node_types
        self.q_lins = nn.ModuleList([nn.Linear(hidden_dim, hidden_dim) for _ in range(num_node_types)])
        self.k_lins = nn.ModuleList([nn.Linear(hidden_dim, hidden_dim) for _ in range(num_node_types)])
        self.v_lins = nn.ModuleList([nn.Linear(hidden_dim, hidden_dim) for _ in range(num_node_types)])

        self.out_lin = nn.Linear(hidden_dim, hidden_dim)

        self.dropout = nn.Dropout(dropout)

    def add_pos_embedding(self, xf, ex, nf):

        B, N, T, _ = xf.shape

        time_embed = self.time_embedding(ex).unsqueeze(1)       # (B, 1, T, F)
        node_embed = self.node_embedding(nf).unsqueeze(0).unsqueeze(2)    # (N, F) -> (1, N, 1, F)

        pos_embed = self.pos_embedding(xf)
        xf = xf + pos_embed

        xf = self.in_lin(torch.cat([xf, time_embed.repeat(1, N, 1, 1), node_embed.repeat(B, 1, T, 1)], dim=-1))
        xf = F.gelu(xf)

        return xf

    def compute_A(self, xf, mask, node_type):
        # CHANGE #5: Added node_type parameter to use node-type-specific weights

        B, N, T, F = xf.shape

        # CHANGE #5: Compute temporal attention with node-type-specific weights
        q = torch.zeros_like(xf)  # (B, N, T, F)
        k = torch.zeros_like(xf)
        v = torch.zeros_like(xf)

        for node_type_idx in range(self.num_node_types):
            # Create mask for nodes of this type
            type_mask = (node_type == node_type_idx)  # (N,)
            if type_mask.any():
                # Apply type-specific transformations to all nodes of this type
                q[:, type_mask] = self.q_lins[node_type_idx](xf[:, type_mask])
                k[:, type_mask] = self.k_lins[node_type_idx](xf[:, type_mask])
                v[:, type_mask] = self.v_lins[node_type_idx](xf[:, type_mask])

        D = q.shape[-1]
        scale = 1. / np.sqrt(D)

        scores = torch.einsum("bnsf, bnft -> bnst", q, k.transpose(2, 3))  # (B, N, T, T)
        scores = scale * scores

        # compute attention & value matrix #
        A = torch.softmax(scores, dim=-1)
        A = A.nan_to_num(0)     # (B, N, T, T)

        t_masking = torch.all(mask, dim=-1).unsqueeze(2)     # (B, N, T) -> (B, N, 1, T)
        conf = 1-torch.sum(A.clone().detach() * t_masking, dim=-1)      # (B, N, T, T) -> (B, N, T)

        rec = torch.einsum("bnst, bntf -> bnsf", A, v)

        return rec, conf

    def forward(self, xf, ex, nf, node_type, mask):      # True=missing
        # CHANGE #5: Added node_type parameter

        B, N, T, _ = xf.shape       # (B, N, T, F)

        # add position embedding
        xf = self.add_pos_embedding(xf, ex, nf)

        # CHANGE #5: Pass node_type to compute_A
        rec, conf = self.compute_A(xf=xf, mask=mask, node_type=node_type)

        rec = self.out_lin(rec)

        return rec, conf


# CHANGE #6: Custom GATv2-style layer with edge features and R-GCN edge type handling
class EdgeGATv2Conv(nn.Module):
    """
    GATv2-style convolution with edge features and R-GCN edge type handling.
    Computes attention over (source_node, edge, target_node) triplets,
    then aggregates separately for each edge type (R-GCN style).
    """

    def __init__(self, hidden_dim, edge_dim, num_edge_types, dropout=0.0):
        super(EdgeGATv2Conv, self).__init__()

        self.hidden_dim = hidden_dim
        self.num_edge_types = num_edge_types

        # Linear transformations for source and target nodes (per edge type)
        self.lin_src = nn.ModuleList([nn.Linear(hidden_dim, hidden_dim) for _ in range(num_edge_types)])
        self.lin_dst = nn.ModuleList([nn.Linear(hidden_dim, hidden_dim) for _ in range(num_edge_types)])
        self.lin_edge = nn.ModuleList([nn.Linear(edge_dim, hidden_dim) for _ in range(num_edge_types)])

        # GATv2 attention mechanism (per edge type)
        self.attn = nn.ModuleList([nn.Linear(hidden_dim, 1) for _ in range(num_edge_types)])

        # Output transformation (per edge type)
        self.lin_out = nn.ModuleList([nn.Linear(hidden_dim, hidden_dim) for _ in range(num_edge_types)])

        self.dropout = nn.Dropout(dropout)

    def forward(self, x, edge_index, edge_attr, edge_type):
        """
        Args:
            x: Node features (N, F) or (B, N, F)
            edge_index: Graph connectivity (2, E)
            edge_attr: Edge features (E, edge_dim)
            edge_type: Edge types (E,)
        Returns:
            Updated node features
        """
        batch_mode = x.dim() == 3
        if batch_mode:
            B, N, F = x.shape
            # Process each batch separately and stack
            outputs = []
            for b in range(B):
                outputs.append(self._forward_single(x[b], edge_index, edge_attr, edge_type))
            return torch.stack(outputs, dim=0)
        else:
            return self._forward_single(x, edge_index, edge_attr, edge_type)

    def _forward_single(self, x, edge_index, edge_attr, edge_type):
        """
        Forward pass for single graph (non-batched).
        """
        N = x.size(0)
        device = x.device

        # Initialize output
        out = torch.zeros_like(x)

        # Process each edge type separately (R-GCN style)
        for edge_type_idx in range(self.num_edge_types):
            # Get edges of this type
            edge_mask = (edge_type == edge_type_idx)
            if not edge_mask.any():
                continue

            edge_index_t = edge_index[:, edge_mask]  # (2, E_t)
            edge_attr_t = edge_attr[edge_mask]  # (E_t, edge_dim)

            src, dst = edge_index_t

            # Transform source nodes, destination nodes, and edges
            x_src = self.lin_src[edge_type_idx](x)[src]  # (E_t, F)
            x_dst = self.lin_dst[edge_type_idx](x)[dst]  # (E_t, F)
            x_edge = self.lin_edge[edge_type_idx](edge_attr_t)  # (E_t, F)

            # GATv2 attention: a(W_src*h_i + W_dst*h_j + W_edge*e_ij)
            alpha_input = F.gelu(x_src + x_dst + x_edge)  # (E_t, F)
            alpha = self.attn[edge_type_idx](alpha_input)  # (E_t, 1)

            # Softmax per destination node
            alpha = softmax(alpha, dst, num_nodes=N)  # (E_t, 1)
            alpha = self.dropout(alpha)

            # Weighted sum of features
            msg = alpha * x_src  # (E_t, F)

            # Aggregate messages for each node
            out_t = torch.zeros(N, self.hidden_dim, device=device)
            out_t.index_add_(0, dst, msg)

            # Apply output transformation
            out_t = self.lin_out[edge_type_idx](out_t)

            # Accumulate across edge types
            out = out + out_t

        return out


class PropagationLayer(nn.Module):

    def __init__(self, hidden_dim, edge_dim, in_len, num_edge_types, device):
        # CHANGE #6: Added edge_dim and num_edge_types parameters

        super(PropagationLayer, self).__init__()

        self.lin = nn.Linear(hidden_dim, hidden_dim)

        self.lin_s = nn.Linear(hidden_dim, hidden_dim)
        self.lin_t = nn.Linear(hidden_dim, hidden_dim)

        # CHANGE #6: Replace SimpleConv with EdgeGATv2Conv
        self.gnn = EdgeGATv2Conv(
            hidden_dim=hidden_dim,
            edge_dim=edge_dim,
            num_edge_types=num_edge_types,
            dropout=0.0
        )

        ones = torch.ones(in_len, in_len).to(device)
        self.t_masking = torch.triu(ones, diagonal=1) - torch.triu(ones, diagonal=2) + torch.triu(ones, diagonal=-1) - torch.triu(ones, diagonal=0)
        self.t_masking = self.t_masking / torch.sum(self.t_masking, dim=-1, keepdim=True)

        self.out_lin = nn.Linear(hidden_dim*3, hidden_dim)

    def t_prop(self, xf, conf=None):

        xf = self.lin_t(xf)

        xf = xf * conf.unsqueeze(-1)
        t_xf = torch.einsum("st, bntf -> bnsf", self.t_masking, xf)       # (B, N, T, F)

        return t_xf

    def s_prop(self, xf, edge_index, edge_attr, edge_type, conf=None):
        # CHANGE #6: Added edge_attr and edge_type parameters

        xf = self.lin_s(xf)     # (B, N, T, F)

        xf = xf.transpose(1, 2)     # (B, N, T, F) -> (B, T, N, F)
        conf = conf.transpose(1, 2)     # (B, N, T) -> (B, T, N)
        xf = xf * conf.unsqueeze(-1)

        # CHANGE #6: Use EdgeGATv2Conv with edge features and edge types
        s_xf = self.gnn(xf, edge_index=edge_index, edge_attr=edge_attr, edge_type=edge_type)

        s_xf = s_xf.transpose(1, 2)

        return s_xf

    def forward(self, xf, conf, edge_index, edge_attr, edge_type):
        # CHANGE #6: Added edge_attr and edge_type parameters

        t_xf = self.t_prop(xf=xf, conf=conf)

        # CHANGE #6: Pass edge_attr and edge_type to s_prop
        s_xf = self.s_prop(xf, edge_index=edge_index, edge_attr=edge_attr, edge_type=edge_type, conf=conf)

        xf = self.lin(xf)

        fin_xf = self.out_lin(torch.cat([xf, t_xf, s_xf], dim=-1))

        return fin_xf


class Model(nn.Module):

    def __init__(self, num_nodes, in_len, in_dim, out_dim, hidden_dim, edge_dim, s_layers,
                 num_layers, time_dim, num_edge_types, num_node_types, device, dropout=0):
        # CHANGE #7: Added edge_dim, num_edge_types, and num_node_types parameters

        super(Model, self).__init__()

        self.in_lin = nn.Linear(in_dim, hidden_dim)

        # CHANGE #1, #2: Pass num_edge_types and num_node_types to SpatialAttention
        self.s_attn = SpatialAttention(
                            num_nodes=num_nodes,
                            in_len=in_len,
                            hidden_dim=hidden_dim,
                            num_layers=s_layers,
                            num_edge_types=num_edge_types,
                            num_node_types=num_node_types,
                            dropout=dropout)

        # CHANGE #4: Pass num_node_types to TemporalAttention
        self.t_attn = TemporalAttention(
                            hidden_dim=hidden_dim,
                            time_dim=time_dim,
                            num_nodes=num_nodes,
                            num_node_types=num_node_types,
                            dropout=dropout)

        self.stage1_lin = nn.Linear(hidden_dim, hidden_dim)

        self.stage2_lin = nn.Linear(hidden_dim, out_dim)

        # CHANGE #6: Pass edge_dim and num_edge_types to PropagationLayer
        self.stage2 = nn.ModuleList([
            PropagationLayer(
                hidden_dim=hidden_dim,
                edge_dim=edge_dim,
                in_len=in_len,
                num_edge_types=num_edge_types,
                device=device
            ) for _ in range(num_layers)
        ])

    def forward(self,
                node_embed: torch.Tensor,     # (N, F)
                x: torch.Tensor,        # (B, N, T, F)
                ex: torch.Tensor,
                edge_index: torch.Tensor,   # (2, E)
                edge_attr: torch.Tensor,  # (E, edge_dim) - CHANGE #7: Added edge features
                edge_type: torch.Tensor,  # (E,) - CHANGE #7: Added edge types
                node_type: torch.Tensor,  # (N,) - CHANGE #7: Added node types
                mask: torch.Tensor,    # (B, N, T, F) True=missing
                ):

        B, N, T, _ = x.shape   # (B, N, T, F)

        xf = self.in_lin(x)
        xf = F.gelu(xf)

        # CHANGE #7: Pass edge_type and node_type to attention modules
        s_rec, s_conf = self.s_attn(xf=xf, mask=mask, node_embed=node_embed,
                                     edge_index=edge_index, edge_type=edge_type, node_type=node_type)
        t_rec, t_conf = self.t_attn(xf=xf, ex=ex, mask=mask, nf=node_embed, node_type=node_type)

        s_conf = s_conf.unsqueeze(-1).repeat(1, 1, T)    # (B, N) -> (B, N, 1) -> (B, N, T)
        conf = (s_conf + t_conf) / 2
        conf[mask.squeeze(-1)==0] = 1

        out = F.gelu(s_rec+t_rec)
        out = self.stage1_lin(out)

        out = torch.where(mask, out, xf)

        # CHANGE #7: Pass edge_attr and edge_type to propagation layers
        for prop in self.stage2:
            out = prop(xf=out, conf=conf, edge_index=edge_index, edge_attr=edge_attr, edge_type=edge_type)
            out = F.gelu(out)
            out = torch.where(mask, out, xf)

        out = self.stage2_lin(out)

        return out
