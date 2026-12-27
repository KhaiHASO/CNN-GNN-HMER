"""Local-Axial Dynamic GATv2 with 2D Relative Position Bias and Zero-Init Gated Residual.

Key improvements over legacy M4 (1-hop static GAT + hard residual):
1. Topology: "local_axial" connects each grid node to its 8-connected local neighbors
   (superscripts, subscripts, adjacent symbols), self-loop, AND all nodes on the same
   row/column (long-range fraction numerator-denominator, sum limits, matching brackets).
2. Attention: GATv2 dynamic attention (Brody et al., ICLR 2022) so attention ranking
   depends on the query node itself rather than collapsing to a static ranking.
3. 2D Relative Position Bias:
   - Exact 3x3 directional bias `rel_bias_local [H, 9]` for 8-connected + self relations.
   - Factorized clipped axial distance bias `rel_bias_y + rel_bias_x` for row/column edges.
4. Zero-Init Gated Residual + Pre-LayerNorm:
   `h = h + tanh(gate) * dropout(GATv2(LN(h)))` with `gate` initialized to 0.
   Guarantees the model starts identically at the TAMER baseline and opens graph channels
   only when they decrease loss.
"""
from __future__ import annotations

from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import FloatTensor, Tensor


def build_local_axial_adjacency(
    height: int,
    width: int,
    mask: Tensor,
    topology: str = "local_axial",
) -> Tensor:
    """Build binary adjacency matrix [B, N, N] (N = H*W) respecting padding mask."""
    assert topology in {"local_axial", "local8"}, f"Unsupported topology: {topology}"
    bsz = mask.shape[0]
    n = height * width
    device = mask.device

    y = torch.arange(height, device=device).view(height, 1).expand(height, width).flatten()
    x = torch.arange(width, device=device).view(1, width).expand(height, width).flatten()
    dy = (y.unsqueeze(0) - y.unsqueeze(1)).abs()
    dx = (x.unsqueeze(0) - x.unsqueeze(1)).abs()

    adj = (dy <= 1) & (dx <= 1)  # 8-connected + self-loop
    if topology == "local_axial":
        axial = (dy == 0) | (dx == 0)  # same row or same column (long-range)
        adj = adj | axial

    adj_batch = adj.unsqueeze(0).expand(bsz, n, n).clone()
    flat_pad = mask.reshape(bsz, n).bool()  # True = padded
    # Zero out edges from/to padded positions
    adj_batch = adj_batch & (~flat_pad.unsqueeze(1)) & (~flat_pad.unsqueeze(2))

    # Restore self-loop for every node (including padded ones) to prevent all-(-inf) Softmax NaN
    diag = torch.eye(n, dtype=torch.bool, device=device).unsqueeze(0)
    adj_batch = adj_batch | diag
    return adj_batch


class LocalAxialGATv2Layer(nn.Module):
    """Multi-head Dynamic GATv2 layer with optional 2D local + axial relative bias."""

    def __init__(
        self,
        d_model: int,
        num_heads: int = 4,
        dropout: float = 0.2,
        leaky_slope: float = 0.2,
        use_relative_bias: bool = True,
        max_rel_dist: int = 8,
    ) -> None:
        super().__init__()
        assert d_model % num_heads == 0, "d_model must be divisible by num_heads"
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.use_relative_bias = use_relative_bias
        self.max_rel_dist = int(max_rel_dist)

        # Separate source (query) and destination (key) linear maps for GATv2
        self.W_src = nn.Linear(d_model, d_model, bias=False)
        self.W_dst = nn.Linear(d_model, d_model, bias=False)
        self.W_val = nn.Linear(d_model, d_model, bias=False)
        self.attn_vec = nn.Parameter(torch.empty(num_heads, self.head_dim))
        self.out_proj = nn.Linear(d_model, d_model)

        if self.use_relative_bias:
            # 3x3 exact directional bias for local 8-connected + self relations (visualizable!)
            self.rel_bias_local = nn.Parameter(torch.zeros(num_heads, 9))
            # Factorized clipped axial distance biases for long-range same-row / same-col edges
            n_bins = 2 * self.max_rel_dist + 1
            self.rel_bias_y = nn.Parameter(torch.zeros(num_heads, n_bins))
            self.rel_bias_x = nn.Parameter(torch.zeros(num_heads, n_bins))
        else:
            self.register_parameter("rel_bias_local", None)
            self.register_parameter("rel_bias_y", None)
            self.register_parameter("rel_bias_x", None)

        self.leaky_relu = nn.LeakyReLU(leaky_slope)
        self.dropout = nn.Dropout(dropout)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.xavier_uniform_(self.W_src.weight)
        nn.init.xavier_uniform_(self.W_dst.weight)
        nn.init.xavier_uniform_(self.W_val.weight)
        nn.init.xavier_uniform_(self.attn_vec.unsqueeze(-1))
        nn.init.xavier_uniform_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)
        if self.rel_bias_local is not None:
            nn.init.zeros_(self.rel_bias_local)
            nn.init.zeros_(self.rel_bias_y)
            nn.init.zeros_(self.rel_bias_x)

    def _compute_rel_bias(self, height: int, width: int, device: torch.device) -> Tensor:
        """Compute [1, H, N, N] relative position bias combining local 3x3 and axial distances."""
        y = torch.arange(height, device=device).view(height, 1).expand(height, width).flatten()
        x = torch.arange(width, device=device).view(1, width).expand(height, width).flatten()
        # Offset from query node i to neighbor node j: (y_j - y_i, x_j - x_i)
        dy = y.unsqueeze(0) - y.unsqueeze(1)  # [N, N]
        dx = x.unsqueeze(0) - x.unsqueeze(1)  # [N, N]

        is_local = (dy.abs() <= 1) & (dx.abs() <= 1)
        local_idx = (dy.clamp(-1, 1) + 1) * 3 + (dx.clamp(-1, 1) + 1)  # 0..8
        local_b = self.rel_bias_local[:, local_idx]  # [num_heads, N, N]

        m = self.max_rel_dist
        dy_bin = dy.clamp(-m, m) + m
        dx_bin = dx.clamp(-m, m) + m
        axial_b = self.rel_bias_y[:, dy_bin] + self.rel_bias_x[:, dx_bin]  # [num_heads, N, N]

        bias = torch.where(is_local.unsqueeze(0), local_b, axial_b)
        return bias.unsqueeze(0)  # [1, num_heads, N, N]

    def forward(
        self,
        h: FloatTensor,
        adj_mask: Tensor,
        height: int,
        width: int,
        return_attn: bool = False,
    ) -> Tuple[FloatTensor, Optional[Tensor]]:
        bsz, n, _ = h.shape
        orig_dtype = h.dtype

        q = self.W_src(h).view(bsz, n, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.W_dst(h).view(bsz, n, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.W_val(h).view(bsz, n, self.num_heads, self.head_dim).transpose(1, 2)

        # GATv2 dynamic attention: apply LeakyReLU AFTER summing q_i + k_j
        # [B, H, N, N, D_h]
        summed = self.leaky_relu(q.unsqueeze(3) + k.unsqueeze(2))
        e = torch.einsum("bhijd,hd->bhij", summed, self.attn_vec)  # [B, H, N, N]

        if self.use_relative_bias and self.rel_bias_local is not None:
            e = e + self._compute_rel_bias(height, width, h.device).to(dtype=e.dtype)

        e = e.masked_fill(~adj_mask.unsqueeze(1), float("-inf"))
        attn = F.softmax(e.float(), dim=-1).to(dtype=orig_dtype)
        attn_drop = self.dropout(attn)

        out = torch.matmul(attn_drop, v)  # [B, H, N, D_h]
        out = out.transpose(1, 2).contiguous().view(bsz, n, self.d_model)
        out = self.out_proj(out)
        if return_attn:
            return out, attn
        return out, None


class GatedLocalAxialGAT(nn.Module):
    """Stack of Pre-LN Local-Axial GATv2 layers with zero-initialized per-channel residual gates."""

    def __init__(
        self,
        d_model: int,
        num_layers: int = 1,
        num_heads: int = 4,
        dropout: float = 0.2,
        topology: str = "local_axial",
        use_relative_bias: bool = True,
        max_rel_dist: int = 8,
    ) -> None:
        super().__init__()
        self.num_layers = num_layers
        self.topology = topology
        self.use_relative_bias = use_relative_bias

        self.pre_norms = nn.ModuleList([nn.LayerNorm(d_model) for _ in range(num_layers)])
        self.layers = nn.ModuleList(
            [
                LocalAxialGATv2Layer(
                    d_model=d_model,
                    num_heads=num_heads,
                    dropout=dropout,
                    use_relative_bias=use_relative_bias,
                    max_rel_dist=max_rel_dist,
                )
                for _ in range(num_layers)
            ]
        )
        self.gates = nn.ParameterList(
            [nn.Parameter(torch.zeros(d_model)) for _ in range(num_layers)]
        )
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        h: FloatTensor,
        mask: Tensor,
        height: int,
        width: int,
        return_attn: bool = False,
    ) -> Tuple[FloatTensor, Optional[list]]:
        adj = build_local_axial_adjacency(height, width, mask, topology=self.topology)
        attn_list = [] if return_attn else None
        for norm, layer, gate in zip(self.pre_norms, self.layers, self.gates):
            h_norm = norm(h)
            h_gat, attn = layer(h_norm, adj, height, width, return_attn=return_attn)
            h = h + torch.tanh(gate).view(1, 1, -1) * self.dropout(h_gat)
            if return_attn:
                attn_list.append(attn)
        return h, attn_list
