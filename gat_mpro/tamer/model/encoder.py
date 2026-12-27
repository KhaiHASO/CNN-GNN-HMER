import math
from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange
from torch import FloatTensor, Tensor

from .gat_mpro import GatedLocalAxialGAT
from .pos_enc import ImgPosEnc


class _Bottleneck(nn.Module):
    def __init__(self, n_channels: int, growth_rate: int, use_dropout: bool):
        super().__init__()
        inter_channels = 4 * growth_rate
        self.bn1 = nn.BatchNorm2d(inter_channels)
        self.conv1 = nn.Conv2d(n_channels, inter_channels, kernel_size=1, bias=False)
        self.bn2 = nn.BatchNorm2d(growth_rate)
        self.conv2 = nn.Conv2d(
            inter_channels, growth_rate, kernel_size=3, padding=1, bias=False
        )
        self.use_dropout = use_dropout
        self.dropout = nn.Dropout(p=0.2)

    def forward(self, x: Tensor) -> Tensor:
        out = F.relu(self.bn1(self.conv1(x)), inplace=True)
        if self.use_dropout:
            out = self.dropout(out)
        out = F.relu(self.bn2(self.conv2(out)), inplace=True)
        if self.use_dropout:
            out = self.dropout(out)
        return torch.cat((x, out), dim=1)


class _SingleLayer(nn.Module):
    def __init__(self, n_channels: int, growth_rate: int, use_dropout: bool):
        super().__init__()
        self.bn1 = nn.BatchNorm2d(n_channels)
        self.conv1 = nn.Conv2d(
            n_channels, growth_rate, kernel_size=3, padding=1, bias=False
        )
        self.use_dropout = use_dropout
        self.dropout = nn.Dropout(p=0.2)

    def forward(self, x: Tensor) -> Tensor:
        out = self.conv1(F.relu(x, inplace=True))
        if self.use_dropout:
            out = self.dropout(out)
        return torch.cat((x, out), dim=1)


class _Transition(nn.Module):
    def __init__(self, n_channels: int, n_out_channels: int, use_dropout: bool):
        super().__init__()
        self.bn1 = nn.BatchNorm2d(n_out_channels)
        self.conv1 = nn.Conv2d(n_channels, n_out_channels, kernel_size=1, bias=False)
        self.use_dropout = use_dropout
        self.dropout = nn.Dropout(p=0.2)

    def forward(self, x: Tensor) -> Tensor:
        out = F.relu(self.bn1(self.conv1(x)), inplace=True)
        if self.use_dropout:
            out = self.dropout(out)
        return F.avg_pool2d(out, 2, ceil_mode=True)


class DenseNet(nn.Module):
    def __init__(
        self,
        growth_rate: int,
        num_layers: int,
        reduction: float = 0.5,
        bottleneck: bool = True,
        use_dropout: bool = True,
    ):
        super().__init__()
        n_channels = 2 * growth_rate
        self.conv1 = nn.Conv2d(
            1, n_channels, kernel_size=7, padding=3, stride=2, bias=False
        )
        self.norm1 = nn.BatchNorm2d(n_channels)
        self.dense1 = self._make_dense(
            n_channels, growth_rate, num_layers, bottleneck, use_dropout
        )
        n_channels += num_layers * growth_rate
        n_out = int(math.floor(n_channels * reduction))
        self.trans1 = _Transition(n_channels, n_out, use_dropout)

        n_channels = n_out
        self.dense2 = self._make_dense(
            n_channels, growth_rate, num_layers, bottleneck, use_dropout
        )
        n_channels += num_layers * growth_rate
        n_out = int(math.floor(n_channels * reduction))
        self.trans2 = _Transition(n_channels, n_out, use_dropout)

        n_channels = n_out
        self.dense3 = self._make_dense(
            n_channels, growth_rate, num_layers, bottleneck, use_dropout
        )
        self.out_channels = n_channels + num_layers * growth_rate
        self.post_norm = nn.BatchNorm2d(self.out_channels)

    @staticmethod
    def _make_dense(n_channels, growth_rate, n_dense_blocks, bottleneck, use_dropout):
        layers = []
        for _ in range(int(n_dense_blocks)):
            if bottleneck:
                layers.append(_Bottleneck(n_channels, growth_rate, use_dropout))
            else:
                layers.append(_SingleLayer(n_channels, growth_rate, use_dropout))
            n_channels += growth_rate
        return nn.Sequential(*layers)

    def forward(self, x: Tensor, x_mask: Tensor) -> Tuple[Tensor, Tensor]:
        out = self.norm1(self.conv1(x))
        out_mask = x_mask[:, 0::2, 0::2]
        out = F.relu(out, inplace=True)
        out = F.max_pool2d(out, 2, ceil_mode=True)
        out_mask = out_mask[:, 0::2, 0::2]

        out = self.dense1(out)
        out = self.trans1(out)
        out_mask = out_mask[:, 0::2, 0::2]

        out = self.dense2(out)
        out = self.trans2(out)
        out_mask = out_mask[:, 0::2, 0::2]

        out = self.dense3(out)
        out = self.post_norm(out)
        return out, out_mask


class Encoder(nn.Module):
    """DenseNet -> Conv 1x1 -> Gated Local-Axial GATv2 (PE-after) -> ImgPosEnc 2D -> LayerNorm."""

    def __init__(
        self,
        d_model: int,
        growth_rate: int,
        num_layers: int,
        use_gat: bool = True,
        gat_num_layers: int = 1,
        gat_num_heads: int = 4,
        gat_dropout: float = 0.2,
        gat_topology: str = "local_axial",
        gat_use_relative_bias: bool = True,
        gat_max_rel_dist: int = 8,
    ):
        super().__init__()
        self.use_gat = use_gat
        self.model = DenseNet(growth_rate=growth_rate, num_layers=num_layers)
        self.feature_proj = nn.Conv2d(self.model.out_channels, d_model, kernel_size=1)

        if self.use_gat:
            self.gat = GatedLocalAxialGAT(
                d_model=d_model,
                num_layers=gat_num_layers,
                num_heads=gat_num_heads,
                dropout=gat_dropout,
                topology=gat_topology,
                use_relative_bias=gat_use_relative_bias,
                max_rel_dist=gat_max_rel_dist,
            )
        else:
            self.gat = None

        self.pos_enc_2d = ImgPosEnc(d_model, normalize=True)
        self.norm = nn.LayerNorm(d_model)

    def forward(
        self, img: FloatTensor, img_mask: Tensor, return_gat_attn: bool = False
    ):
        feature, mask = self.model(img, img_mask)
        feature = self.feature_proj(feature)
        feature = rearrange(feature, "b d h w -> b h w d")
        bsz, h, w, d = feature.shape

        attn_list = None
        if self.use_gat and self.gat is not None:
            nodes = feature.reshape(bsz, h * w, d)
            nodes, attn_list = self.gat(nodes, mask, h, w, return_attn=return_gat_attn)
            feature = nodes.view(bsz, h, w, d)

        # Apply 2D absolute positional encoding AFTER GAT so GAT focuses purely on relative geometry
        feature = self.pos_enc_2d(feature, mask)
        feature = self.norm(feature)
        if return_gat_attn:
            return feature, mask, attn_list
        return feature, mask
