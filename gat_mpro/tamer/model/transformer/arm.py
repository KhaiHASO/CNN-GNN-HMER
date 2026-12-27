import torch
import torch.nn as nn
from einops import rearrange, repeat
from torch import Tensor


class MaskBatchNorm2d(nn.Module):
    def __init__(self, num_features: int):
        super().__init__()
        self.bn = nn.BatchNorm1d(num_features)

    def forward(self, x: Tensor, mask: Tensor) -> Tensor:
        orig_dtype = x.dtype
        x = rearrange(x, "b d h w -> b h w d")
        not_mask = ~mask.squeeze(1)

        flat_x = x[not_mask, :]
        if flat_x.shape[0] > 0:
            if self.training and flat_x.shape[0] == 1:
                # Guard against single-element BatchNorm failure during training
                normed = flat_x.float()
            else:
                normed = self.bn(flat_x.float())
            x = x.clone()
            x[not_mask, :] = normed.to(dtype=orig_dtype)

        return rearrange(x, "b h w d -> b d h w")


class AttentionRefinementModule(nn.Module):
    def __init__(self, nhead: int, dc: int, cross_coverage: bool, self_coverage: bool):
        super().__init__()
        assert cross_coverage or self_coverage
        self.nhead = nhead
        self.cross_coverage = cross_coverage
        self.self_coverage = self_coverage

        in_chs = 2 * nhead if (cross_coverage and self_coverage) else nhead
        self.conv = nn.Conv2d(in_chs, dc, kernel_size=5, padding=2)
        self.act = nn.ReLU(inplace=True)
        self.proj = nn.Conv2d(dc, nhead, kernel_size=1, bias=False)
        self.post_norm = MaskBatchNorm2d(nhead)

    def forward(
        self, prev_attn: Tensor, key_padding_mask: Tensor, h: int, curr_attn: Tensor
    ) -> Tensor:
        t = curr_attn.shape[1]
        mask = repeat(key_padding_mask, "b (h w) -> (b t) () h w", h=h, t=t)

        curr_attn = rearrange(curr_attn, "(b n) t l -> b n t l", n=self.nhead)
        prev_attn = rearrange(prev_attn, "(b n) t l -> b n t l", n=self.nhead)

        attns = []
        if self.cross_coverage:
            attns.append(prev_attn)
        if self.self_coverage:
            attns.append(curr_attn)
        attns = torch.cat(attns, dim=1)

        attns = attns.cumsum(dim=2) - attns
        attns = rearrange(attns, "b n t (h w) -> (b t) n h w", h=h)

        cov = self.act(self.conv(attns))
        cov = cov.masked_fill(mask, 0.0)
        cov = self.proj(cov)
        cov = self.post_norm(cov, mask)

        return rearrange(cov, "(b t) n h w -> (b n) t (h w)", t=t)
