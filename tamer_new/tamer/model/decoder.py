from typing import List, Tuple

import torch
import torch.nn as nn
from einops import rearrange
from torch import FloatTensor, Tensor

from tamer.datamodule import vocab
from tamer.model.pos_enc import WordPosEnc
from tamer.model.transformer.arm import AttentionRefinementModule
from tamer.model.transformer.transformer_decoder import (
    TransformerDecoder,
    TransformerDecoderLayer,
)
from tamer.utils.generation_utils import DecodeModel


class StructSimOneDir(nn.Module):
    def __init__(self, d_model: int):
        super().__init__()
        self.trm = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(
                d_model, nhead=8, dim_feedforward=1024, dropout=0.3
            ),
            num_layers=1,
            enable_nested_tensor=False,
        )
        self.to_q = nn.Linear(d_model, d_model)
        self.to_k = nn.Linear(d_model, d_model)
        self.to_sim = nn.Sequential(nn.ReLU(inplace=True), nn.Linear(d_model, 1))

    def forward(self, tgt: Tensor, tgt_key_padding_mask: Tensor) -> Tensor:
        tgt = self.trm(src=tgt, src_key_padding_mask=tgt_key_padding_mask)
        q = rearrange(self.to_q(tgt), "t b d -> b t () d")
        k = rearrange(self.to_k(tgt), "l b d -> b () l d")
        sim = self.to_sim(q + k).squeeze(-1)
        return sim.masked_fill(tgt_key_padding_mask[:, None, :], float("-inf"))


class StructSim(nn.Module):
    def __init__(self, d_model: int):
        super().__init__()
        self.l2r_struct_sim = StructSimOneDir(d_model)
        self.r2l_struct_sim = StructSimOneDir(d_model)

    def forward(self, out: Tensor, src_key_padding_mask: Tensor) -> Tensor:
        l2r_out, r2l_out = torch.chunk(out, 2, dim=1)
        l2r_kp_mask, r2l_kp_mask = torch.chunk(src_key_padding_mask, 2, dim=0)
        l2r_sim = self.l2r_struct_sim(l2r_out, l2r_kp_mask)
        r2l_sim = self.r2l_struct_sim(r2l_out, r2l_kp_mask)
        return torch.cat((l2r_sim, r2l_sim), dim=0)


def _build_transformer_decoder(
    d_model: int,
    nhead: int,
    num_decoder_layers: int,
    dim_feedforward: int,
    dropout: float,
    dc: int,
    cross_coverage: bool,
    self_coverage: bool,
) -> TransformerDecoder:
    decoder_layer = TransformerDecoderLayer(
        d_model=d_model,
        nhead=nhead,
        dim_feedforward=dim_feedforward,
        dropout=dropout,
    )
    arm = (
        AttentionRefinementModule(nhead, dc, cross_coverage, self_coverage)
        if (cross_coverage or self_coverage)
        else None
    )
    return TransformerDecoder(decoder_layer, num_decoder_layers, arm)


class Decoder(DecodeModel):
    def __init__(
        self,
        d_model: int,
        nhead: int,
        num_decoder_layers: int,
        dim_feedforward: int,
        dropout: float,
        dc: int,
        cross_coverage: bool,
        self_coverage: bool,
        vocab_size: int = 113,
    ):
        super().__init__()
        self.word_embed = nn.Sequential(
            nn.Embedding(vocab_size, d_model), nn.LayerNorm(d_model)
        )
        self.pos_enc = WordPosEnc(d_model=d_model)
        self.norm = nn.LayerNorm(d_model)
        self.model = _build_transformer_decoder(
            d_model=d_model,
            nhead=nhead,
            num_decoder_layers=num_decoder_layers,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            dc=dc,
            cross_coverage=cross_coverage,
            self_coverage=self_coverage,
        )
        self.proj = nn.Linear(d_model, vocab_size)
        self.struct_sim = StructSim(d_model)

    @staticmethod
    def _build_attention_mask(length: int, device: torch.device) -> Tensor:
        mask = torch.full((length, length), fill_value=True, dtype=torch.bool, device=device)
        mask.triu_(1)
        return mask

    def forward(
        self, src: FloatTensor, src_mask: Tensor, tgt: Tensor
    ) -> Tuple[FloatTensor, FloatTensor]:
        _, length = tgt.size()
        tgt_mask = self._build_attention_mask(length, tgt.device)
        tgt_pad_mask = tgt == vocab.PAD_IDX

        tgt = self.norm(self.pos_enc(self.word_embed(tgt)))

        h = src.shape[1]
        src = rearrange(src, "b h w d -> (h w) b d")
        src_mask = rearrange(src_mask, "b h w -> b (h w)")
        tgt = rearrange(tgt, "b l d -> l b d")

        out = self.model(
            tgt=tgt,
            memory=src,
            height=h,
            tgt_mask=tgt_mask,
            tgt_key_padding_mask=tgt_pad_mask,
            memory_key_padding_mask=src_mask,
        )

        sim = self.struct_sim(out, tgt_pad_mask)
        out = self.proj(rearrange(out, "l b d -> b l d"))
        return out, sim

    def transform(
        self, src: List[FloatTensor], src_mask: List[Tensor], input_ids: Tensor
    ) -> Tuple[FloatTensor, FloatTensor]:
        assert len(src) == 1 and len(src_mask) == 1
        return self(src[0], src_mask[0], input_ids)
