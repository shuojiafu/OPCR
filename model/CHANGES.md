# Model Changes Documentation

## Overview
This document describes the modifications made to create `model.py` from the original `opcr.py`. The changes implement three main improvements:
1. **R-GCN with edge types** for spatial embedding updates
2. **GATv2-style edge features** with R-GCN aggregation
3. **Node-type-specific weight matrices** for attention mechanisms

---

## CHANGE #1: R-GCN for Spatial Embedding (Lines 6, 20-22, 43-46)

### Original Code (opcr.py:5, 19, 40-42):
```python
from torch_geometric.nn import GraphConv, SimpleConv

# In SpatialAttention.__init__:
self.gnns = nn.ModuleList([GraphConv(hidden_dim, hidden_dim, aggr='mean')] * num_layers)

# In add_pos_embedding:
for gnn in self.gnns:
    nf = gnn(nf, edge_index)
    nf = F.gelu(nf)
```

### New Code (model.py:6, 20-24, 46-49):
```python
from torch_geometric.nn import RGCNConv  # Import R-GCN

# In SpatialAttention.__init__:
self.gnns = nn.ModuleList([
    RGCNConv(hidden_dim, hidden_dim, num_relations=num_edge_types)
    for _ in range(num_layers)
])

# In add_pos_embedding with edge_type parameter:
for gnn in self.gnns:
    nf = gnn(nf, edge_index, edge_type)  # Pass edge_type to R-GCN
    nf = F.gelu(nf)
```

### Why This Change:
- **R-GCN (Relational Graph Convolutional Network)** handles multiple edge types by learning separate weight matrices for each relation type
- In the first step of spatial sparse attention, this allows the model to differentiate between different types of spatial relationships (e.g., "nearby", "connected to", "influences")
- The edge types enable more expressive spatial embeddings by capturing heterogeneous graph structures

---

## CHANGE #2: Node-Type-Specific Weights in SpatialAttention (Lines 27-32, 75-91)

### Original Code (opcr.py:22-24, 73-75):
```python
# Single weight matrices for all nodes
self.q_lin = nn.Linear(hidden_dim, hidden_dim)
self.k_lin = nn.Linear(hidden_dim, hidden_dim)
self.v_lin = nn.Linear(hidden_dim, hidden_dim)

# In compute_A:
q = self.q_lin(nf)      # (N, F)
k = self.k_lin(nf)
v = self.v_lin(xf)      # (B, N, F)
```

### New Code (model.py:27-32, 75-91):
```python
# Multiple weight matrices, one per node type
self.num_node_types = num_node_types
self.q_lins = nn.ModuleList([nn.Linear(hidden_dim, hidden_dim) for _ in range(num_node_types)])
self.k_lins = nn.ModuleList([nn.Linear(hidden_dim, hidden_dim) for _ in range(num_node_types)])
self.v_lins = nn.ModuleList([nn.Linear(hidden_dim, hidden_dim) for _ in range(num_node_types)])

# In compute_A with node_type parameter:
q = torch.zeros_like(nf)  # (N, F)
k = torch.zeros_like(nf)
v = torch.zeros_like(xf)  # (B, N, F)

for node_type_idx in range(self.num_node_types):
    type_mask = (node_type == node_type_idx)  # (N,)
    if type_mask.any():
        # Apply type-specific transformations
        q[type_mask] = self.q_lins[node_type_idx](nf[type_mask])
        k[type_mask] = self.k_lins[node_type_idx](nf[type_mask])
        v[:, type_mask] = self.v_lins[node_type_idx](xf[:, type_mask])
```

### Why This Change:
- Different node types (e.g., sensors, actuators, locations) may have different semantic meanings
- Node-type-specific weight matrices allow the attention mechanism to learn specialized transformations for each type
- This improves the model's ability to capture heterogeneous node interactions in the spatial attention

---

## CHANGE #3: Updated SpatialAttention Forward Pass (Lines 115-130)

### Original Code (opcr.py:98-114):
```python
def forward(self,
            node_embed: torch.Tensor,     # (N, F)
            xf: torch.Tensor,        # (B, N, T, F)
            edge_index: torch.Tensor,   # (2, E)
            mask: torch.Tensor    # (B, N, T, F) True=missing
):
    # ...
    xf, nf = self.add_pos_embedding(xf=xf, nf=node_embed, edge_index=edge_index)
    rec, conf = self.compute_A(xf=xf, nf=nf, mask=mask)
```

### New Code (model.py:115-130):
```python
def forward(self,
            node_embed: torch.Tensor,     # (N, F)
            xf: torch.Tensor,        # (B, N, T, F)
            edge_index: torch.Tensor,   # (2, E)
            edge_type: torch.Tensor,  # (E,) - NEW
            node_type: torch.Tensor,  # (N,) - NEW
            mask: torch.Tensor    # (B, N, T, F) True=missing
):
    # ...
    xf, nf = self.add_pos_embedding(xf=xf, nf=node_embed, edge_index=edge_index, edge_type=edge_type)
    rec, conf = self.compute_A(xf=xf, nf=nf, mask=mask, node_type=node_type)
```

### Why This Change:
- Passes edge_type and node_type information throughout the spatial attention pipeline
- Enables R-GCN and node-type-specific attention mechanisms

---

## CHANGE #4: Node-Type-Specific Weights in TemporalAttention (Lines 138-142, 168-183)

### Original Code (opcr.py:130-132, 155-157):
```python
# Single weight matrices
self.q_lin = nn.Linear(hidden_dim, hidden_dim)
self.k_lin = nn.Linear(hidden_dim, hidden_dim)
self.v_lin = nn.Linear(hidden_dim, hidden_dim)

# In compute_A:
q = self.q_lin(xf)
k = self.k_lin(xf)
v = self.v_lin(xf)
```

### New Code (model.py:138-142, 168-183):
```python
# Multiple weight matrices, one per node type
self.num_node_types = num_node_types
self.q_lins = nn.ModuleList([nn.Linear(hidden_dim, hidden_dim) for _ in range(num_node_types)])
self.k_lins = nn.ModuleList([nn.Linear(hidden_dim, hidden_dim) for _ in range(num_node_types)])
self.v_lins = nn.ModuleList([nn.Linear(hidden_dim, hidden_dim) for _ in range(num_node_types)])

# In compute_A with node_type parameter:
q = torch.zeros_like(xf)  # (B, N, T, F)
k = torch.zeros_like(xf)
v = torch.zeros_like(xf)

for node_type_idx in range(self.num_node_types):
    type_mask = (node_type == node_type_idx)  # (N,)
    if type_mask.any():
        q[:, type_mask] = self.q_lins[node_type_idx](xf[:, type_mask])
        k[:, type_mask] = self.k_lins[node_type_idx](xf[:, type_mask])
        v[:, type_mask] = self.v_lins[node_type_idx](xf[:, type_mask])
```

### Why This Change:
- Similar to spatial attention, temporal attention benefits from node-type-specific transformations
- Different node types may have different temporal patterns (e.g., slow-changing vs. fast-changing)
- Allows the model to learn specialized temporal attention for each node type

---

## CHANGE #5: Updated TemporalAttention Forward Pass (Lines 198-205)

### Original Code (opcr.py:176-188):
```python
def forward(self, xf, ex, nf, mask):      # True=missing
    # ...
    rec, conf = self.compute_A(xf=xf, mask=mask)
```

### New Code (model.py:198-205):
```python
def forward(self, xf, ex, nf, node_type, mask):      # True=missing
    # ...
    rec, conf = self.compute_A(xf=xf, mask=mask, node_type=node_type)
```

### Why This Change:
- Passes node_type to enable node-type-specific temporal attention

---

## CHANGE #6: Custom EdgeGATv2Conv Layer (Lines 207-288)

### Original Code (opcr.py:202):
```python
self.gnn = SimpleConv(aggr="mean")
```

### New Code (model.py:207-288):
```python
class EdgeGATv2Conv(nn.Module):
    """
    GATv2-style convolution with edge features and R-GCN edge type handling.
    Computes attention over (source_node, edge, target_node) triplets,
    then aggregates separately for each edge type (R-GCN style).
    """

    def __init__(self, hidden_dim, edge_dim, num_edge_types, dropout=0.0):
        super(EdgeGATv2Conv, self).__init__()

        # Per-edge-type transformations
        self.lin_src = nn.ModuleList([nn.Linear(hidden_dim, hidden_dim) for _ in range(num_edge_types)])
        self.lin_dst = nn.ModuleList([nn.Linear(hidden_dim, hidden_dim) for _ in range(num_edge_types)])
        self.lin_edge = nn.ModuleList([nn.Linear(edge_dim, hidden_dim) for _ in range(num_edge_types)])

        # GATv2 attention (per edge type)
        self.attn = nn.ModuleList([nn.Linear(hidden_dim, 1) for _ in range(num_edge_types)])

        # Output transformation (per edge type)
        self.lin_out = nn.ModuleList([nn.Linear(hidden_dim, hidden_dim) for _ in range(num_edge_types)])

    def forward(self, x, edge_index, edge_attr, edge_type):
        # For each edge type separately:
        for edge_type_idx in range(self.num_edge_types):
            # Get edges of this type
            edge_mask = (edge_type == edge_type_idx)
            edge_index_t = edge_index[:, edge_mask]
            edge_attr_t = edge_attr[edge_mask]

            src, dst = edge_index_t

            # Transform source, destination, and edge features
            x_src = self.lin_src[edge_type_idx](x)[src]
            x_dst = self.lin_dst[edge_type_idx](x)[dst]
            x_edge = self.lin_edge[edge_type_idx](edge_attr_t)

            # GATv2 attention: a(W_src*h_i + W_dst*h_j + W_edge*e_ij)
            alpha_input = F.gelu(x_src + x_dst + x_edge)
            alpha = self.attn[edge_type_idx](alpha_input)
            alpha = softmax(alpha, dst, num_nodes=N)

            # Aggregate weighted features
            msg = alpha * x_src
            out_t.index_add_(0, dst, msg)
            out_t = self.lin_out[edge_type_idx](out_t)

            # Sum across edge types
            out = out + out_t
```

### Why This Change:
- **GATv2 attention mechanism**: Computes attention based on (source_node, edge, target_node) triplets
- **Edge features**: Incorporates edge attributes (e.g., distance, connection strength) into the attention computation
- **R-GCN style aggregation**: Processes each edge type separately with its own parameters, then sums the results
- **More expressive**: Can learn complex relationships between nodes and edges of different types
- Used in the final propagation layer to aggregate information with edge awareness

---

## CHANGE #7: Updated PropagationLayer and Model (Lines 290-400)

### Original Code (opcr.py:202, 219, 232, 272-303):
```python
# PropagationLayer.__init__:
self.gnn = SimpleConv(aggr="mean")

# PropagationLayer.s_prop:
def s_prop(self, xf, edge_index, conf=None):
    s_xf = self.gnn(xf, edge_index=edge_index)

# PropagationLayer.forward:
def forward(self, xf, conf, edge_index):
    s_xf = self.s_prop(xf, edge_index=edge_index, conf=conf)

# Model forward:
def forward(self, node_embed, x, ex, edge_index, mask):
    s_rec, s_conf = self.s_attn(xf=xf, mask=mask, node_embed=node_embed, edge_index=edge_index)
    t_rec, t_conf = self.t_attn(xf=xf, ex=ex, mask=mask, nf=node_embed)

    for prop in self.stage2:
        out = prop(xf=out, conf=conf, edge_index=edge_index)
```

### New Code (model.py:295-310, 325-335, 341-400):
```python
# PropagationLayer.__init__:
self.gnn = EdgeGATv2Conv(
    hidden_dim=hidden_dim,
    edge_dim=edge_dim,
    num_edge_types=num_edge_types,
    dropout=0.0
)

# PropagationLayer.s_prop:
def s_prop(self, xf, edge_index, edge_attr, edge_type, conf=None):
    s_xf = self.gnn(xf, edge_index=edge_index, edge_attr=edge_attr, edge_type=edge_type)

# PropagationLayer.forward:
def forward(self, xf, conf, edge_index, edge_attr, edge_type):
    s_xf = self.s_prop(xf, edge_index=edge_index, edge_attr=edge_attr, edge_type=edge_type, conf=conf)

# Model forward:
def forward(self, node_embed, x, ex, edge_index, edge_attr, edge_type, node_type, mask):
    s_rec, s_conf = self.s_attn(xf=xf, mask=mask, node_embed=node_embed,
                                 edge_index=edge_index, edge_type=edge_type, node_type=node_type)
    t_rec, t_conf = self.t_attn(xf=xf, ex=ex, mask=mask, nf=node_embed, node_type=node_type)

    for prop in self.stage2:
        out = prop(xf=out, conf=conf, edge_index=edge_index, edge_attr=edge_attr, edge_type=edge_type)
```

### Why This Change:
- Threads edge_attr, edge_type, and node_type through the entire model
- Enables all the improvements above to work together
- Model now requires these additional inputs to function

---

## Summary of Input Requirements

### Original Model (opcr.py):
```python
output = model(
    node_embed=node_embed,  # (N, F)
    x=x,                    # (B, N, T, F)
    ex=ex,                  # (B, T, time_dim)
    edge_index=edge_index,  # (2, E)
    mask=mask              # (B, N, T, F)
)
```

### New Model (model.py):
```python
output = model(
    node_embed=node_embed,  # (N, F)
    x=x,                    # (B, N, T, F)
    ex=ex,                  # (B, T, time_dim)
    edge_index=edge_index,  # (2, E)
    edge_attr=edge_attr,    # (E, edge_dim) - NEW
    edge_type=edge_type,    # (E,) - NEW, integer tensor with edge type IDs
    node_type=node_type,    # (N,) - NEW, integer tensor with node type IDs
    mask=mask              # (B, N, T, F)
)
```

### New Hyperparameters:
```python
model = Model(
    num_nodes=num_nodes,
    in_len=in_len,
    in_dim=in_dim,
    out_dim=out_dim,
    hidden_dim=hidden_dim,
    edge_dim=edge_dim,          # NEW - dimension of edge features
    s_layers=s_layers,
    num_layers=num_layers,
    time_dim=time_dim,
    num_edge_types=num_edge_types,  # NEW - number of edge relation types
    num_node_types=num_node_types,  # NEW - number of node types
    device=device,
    dropout=dropout
)
```

---

## Benefits of These Changes

1. **R-GCN in Spatial Embedding**: Captures heterogeneous spatial relationships through edge types
2. **GATv2 with Edge Features**: Incorporates edge attributes into attention computation for richer representations
3. **Node-Type-Specific Attention**: Learns specialized attention patterns for different node types
4. **Better Heterogeneity Handling**: Model can now handle heterogeneous graphs with multiple node and edge types
5. **More Expressive Power**: Increased model capacity to capture complex spatiotemporal patterns

---

## Implementation Notes

1. **Edge Types**: Should be integer tensor with values in [0, num_edge_types-1]
2. **Node Types**: Should be integer tensor with values in [0, num_node_types-1]
3. **Edge Features**: Can include any edge-level information (distance, strength, etc.)
4. **Backward Compatibility**: This is NOT backward compatible with the original model due to signature changes
5. **Performance**: Increased model complexity may require more training time and memory
