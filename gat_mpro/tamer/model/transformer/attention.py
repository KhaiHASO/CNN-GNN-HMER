from typing import Callable, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from torch.nn.init import constant_, xavier_uniform_


class MultiheadAttention(nn.Module):
    def __init__(self, embed_dim: int, num_heads: int, dropout: float = 0.0, bias: bool = True):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.dropout = dropout
        self.head_dim = embed_dim // num_heads
        assert self.head_dim * num_heads == embed_dim, "embed_dim must be divisible by num_heads"

        self.in_proj_weight = nn.Parameter(torch.empty(3 * embed_dim, embed_dim))
        if bias:
            self.in_proj_bias = nn.Parameter(torch.empty(3 * embed_dim))
        else:
            self.register_parameter("in_proj_bias", None)
        self.out_proj = nn.Linear(embed_dim, embed_dim, bias=bias)

        xavier_uniform_(self.in_proj_weight)
        if self.in_proj_bias is not None:
            constant_(self.in_proj_bias, 0.0)
            constant_(self.out_proj.bias, 0.0)

    def forward(
        self,
        query: Tensor,
        key: Tensor,
        value: Tensor,
        arm: Optional[Callable] = None,
        key_padding_mask: Optional[Tensor] = None,
        need_weights: bool = True,
        attn_mask: Optional[Tensor] = None,
    ) -> Tuple[Tensor, Optional[Tensor]]:
        tgt_len, bsz, embed_dim = query.size()
        assert embed_dim == self.embed_dim
        head_dim = self.head_dim
        num_heads = self.num_heads
        scaling = float(head_dim) ** -0.5

        if query is key and key is value:
            q, k, v = F.linear(query, self.in_proj_weight, self.in_proj_bias).chunk(3, dim=-1)
        else:
            b_q = self.in_proj_bias[:embed_dim] if self.in_proj_bias is not None else None
            b_k = (
                self.in_proj_bias[embed_dim : 2 * embed_dim]
                if self.in_proj_bias is not None
                else None
            )
            b_v = self.in_proj_bias[2 * embed_dim :] if self.in_proj_bias is not None else None
            q = F.linear(query, self.in_proj_weight[:embed_dim], b_q)
            k = F.linear(key, self.in_proj_weight[embed_dim : 2 * embed_dim], b_k)
            v = F.linear(value, self.in_proj_weight[2 * embed_dim :], b_v)

        q = q * scaling

        if attn_mask is not None:
            assert attn_mask.dtype in (
                torch.float32,
                torch.float64,
                torch.float16,
                torch.bfloat16,
                torch.bool,
            ), f"Unsupported attn_mask dtype: {attn_mask.dtype}"
            if attn_mask.dim() == 2:
                attn_mask = attn_mask.unsqueeze(0)

        q = q.contiguous().view(tgt_len, bsz * num_heads, head_dim).transpose(0, 1)
        k = k.contiguous().view(-1, bsz * num_heads, head_dim).transpose(0, 1)
        v = v.contiguous().view(-1, bsz * num_heads, head_dim).transpose(0, 1)
        src_len = k.size(1)

        attn_output_weights = torch.bmm(q, k.transpose(1, 2))

        def mask_softmax_dropout(dots: Tensor) -> Tensor:
            out = dots
            if attn_mask is not None:
                if attn_mask.dtype == torch.bool:
                    out = out.masked_fill(attn_mask, float("-inf"))
                else:
                    out = out + attn_mask
            if key_padding_mask is not None:
                out = out.view(bsz, num_heads, tgt_len, src_len)
                out = out.masked_fill(
                    key_padding_mask.unsqueeze(1).unsqueeze(2), float("-inf")
                )
                out = out.view(bsz * num_heads, tgt_len, src_len)
            attn = F.softmax(out.float(), dim=-1).to(dtype=q.dtype)
            return F.dropout(attn, p=self.dropout, training=self.training)

        attention = mask_softmax_dropout(attn_output_weights)
        if arm is not None:
            attn_output_weights = attn_output_weights - arm(attention)
            attention = mask_softmax_dropout(attn_output_weights)

        attn_output = torch.bmm(attention, v)
        attn_output = attn_output.transpose(0, 1).contiguous().view(tgt_len, bsz, embed_dim)
        attn_output = F.linear(attn_output, self.out_proj.weight, self.out_proj.bias)
        return (attn_output, attention) if need_weights else (attn_output, None)
