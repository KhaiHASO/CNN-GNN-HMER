from typing import List, Tuple

import torch
import torch.nn as nn
from torch import FloatTensor, Tensor

from tamer.utils.utils import Hypothesis

from .decoder import Decoder
from .encoder import Encoder


class TAMER(nn.Module):
    def __init__(
        self,
        d_model: int,
        growth_rate: int,
        num_layers: int,
        nhead: int,
        num_decoder_layers: int,
        dim_feedforward: int,
        dropout: float,
        dc: int,
        cross_coverage: bool,
        self_coverage: bool,
        vocab_size: int = 113,
        use_gat: bool = True,
        gat_num_layers: int = 1,
        gat_num_heads: int = 4,
        gat_dropout: float = 0.2,
        gat_topology: str = "local_axial",
        gat_use_relative_bias: bool = True,
        gat_max_rel_dist: int = 8,
    ):
        super().__init__()
        self.encoder = Encoder(
            d_model=d_model,
            growth_rate=growth_rate,
            num_layers=num_layers,
            use_gat=use_gat,
            gat_num_layers=gat_num_layers,
            gat_num_heads=gat_num_heads,
            gat_dropout=gat_dropout,
            gat_topology=gat_topology,
            gat_use_relative_bias=gat_use_relative_bias,
            gat_max_rel_dist=gat_max_rel_dist,
        )
        self.decoder = Decoder(
            d_model=d_model,
            nhead=nhead,
            num_decoder_layers=num_decoder_layers,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            dc=dc,
            cross_coverage=cross_coverage,
            self_coverage=self_coverage,
            vocab_size=vocab_size,
        )

    def forward(
        self, img: FloatTensor, img_mask: Tensor, tgt: Tensor
    ) -> Tuple[FloatTensor, FloatTensor]:
        feature, mask = self.encoder(img, img_mask)
        feature = torch.cat((feature, feature), dim=0)
        mask = torch.cat((mask, mask), dim=0)
        return self.decoder(feature, mask, tgt)

    def beam_search(
        self,
        img: FloatTensor,
        img_mask: Tensor,
        beam_size: int,
        max_len: int,
        alpha: float,
        early_stopping: bool,
        temperature: float,
        **kwargs,
    ) -> List[Hypothesis]:
        feature, mask = self.encoder(img, img_mask)
        return self.decoder.beam_search(
            [feature], [mask], beam_size, max_len, alpha, early_stopping, temperature
        )
