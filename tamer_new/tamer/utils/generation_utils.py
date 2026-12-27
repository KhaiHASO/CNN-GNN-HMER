from abc import abstractmethod
from typing import List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange, repeat
from torch import FloatTensor, Tensor

from tamer.datamodule import vocab
from tamer.utils.utils import Hypothesis, ce_loss, to_struct_output, to_tgt_output

from .beam_search import BeamSearchScorer


class DecodeModel(nn.Module):
    @abstractmethod
    def transform(
        self, src: List[FloatTensor], src_mask: List[Tensor], input_ids: Tensor
    ) -> Tuple[FloatTensor, FloatTensor]:
        raise NotImplementedError("Subclasses must implement transform().")

    def beam_search(
        self,
        src: List[FloatTensor],
        src_mask: List[Tensor],
        beam_size: int,
        max_len: int,
        alpha: float,
        early_stopping: bool,
        temperature: float,
    ) -> List[Hypothesis]:
        device = src[0].device
        batch_size = src[0].shape[0] * 2
        batch_beam_size = batch_size * beam_size
        half_bb_size = batch_beam_size // 2

        src_bi = [torch.cat((s, s), dim=0) for s in src]
        mask_bi = [torch.cat((m, m), dim=0) for m in src_mask]

        l2r = torch.full(
            (batch_size // 2, 1), fill_value=vocab.SOS_IDX, dtype=torch.long, device=device
        )
        r2l = torch.full(
            (batch_size // 2, 1), fill_value=vocab.EOS_IDX, dtype=torch.long, device=device
        )
        input_ids = torch.cat((l2r, r2l), dim=0)

        beam_scorer = BeamSearchScorer(batch_size, beam_size, alpha, early_stopping, device)

        hyps, scores = self._beam_search(
            src=src_bi,
            src_mask=mask_bi,
            input_ids=input_ids,
            beam_scorer=beam_scorer,
            beam_size=beam_size,
            max_len=max_len,
            temperature=temperature,
        )

        for i in range(half_bb_size, batch_beam_size):
            hyps[i] = torch.flip(hyps[i], dims=[0])

        lens = [len(h) + 1 for h in hyps]
        max_l = max(lens)
        r2l_tgt, r2l_out = to_tgt_output(
            hyps[:half_bb_size], "r2l", device, pad_to_len=max_l
        )
        l2r_tgt, l2r_out = to_tgt_output(
            hyps[half_bb_size:], "l2r", device, pad_to_len=max_l
        )
        tgt = torch.cat((l2r_tgt, r2l_tgt), dim=0)
        out = torch.cat((l2r_out, r2l_out), dim=0)

        src_rep = [repeat(s, "b ... -> (b m) ...", m=beam_size) for s in src_bi]
        mask_rep = [repeat(m, "b ... -> (b m) ...", m=beam_size) for m in mask_bi]

        rev_scores = self._rate(src_rep, mask_rep, tgt, out, alpha, temperature)
        rev_scores = torch.cat(
            (rev_scores[half_bb_size:], rev_scores[:half_bb_size]), dim=0
        )

        l2r_tgt_s, _ = to_tgt_output(hyps, "l2r", device)
        r2l_tgt_s, _ = to_tgt_output(hyps, "r2l", device)
        tgt_s = torch.cat((l2r_tgt_s, r2l_tgt_s), dim=0)
        _, sim = self.transform(
            [src_rep[0].repeat(2, 1, 1, 1)], [mask_rep[0].repeat(2, 1, 1)], tgt_s
        )

        struct_out, illegal = to_struct_output(hyps, device)
        seq_l = struct_out.shape[1]
        struct_loss = ce_loss(sim, struct_out, ignore_idx=-1, reduction="none")
        struct_loss = rearrange(struct_loss, "(b l) -> b l", l=seq_l)
        n_valid = (struct_out != -1).sum(dim=1).clamp(min=1)
        struct_score = -torch.sum(struct_loss, dim=-1) / n_valid
        struct_score = rearrange(struct_score, "(n b) -> n b", n=2).mean(dim=0)

        total_scores = scores.float() + rev_scores.float() + struct_score.float()
        total_scores = total_scores.masked_fill(illegal, float("-inf"))

        total_scores = rearrange(total_scores, "(b m) -> b m", b=batch_size)
        l2r_scores, r2l_scores = torch.chunk(total_scores, 2, dim=0)
        combined = torch.cat((l2r_scores, r2l_scores), dim=1)

        best_scores, best_indices = torch.max(combined, dim=1)
        best_split = torch.div(best_indices, beam_size, rounding_mode="floor")
        best_local = best_indices % beam_size
        batch_indices = torch.arange(0, batch_size // 2, dtype=torch.long, device=device)
        chosen = best_split * half_bb_size + batch_indices * beam_size + best_local

        return [Hypothesis(hyps[int(idx.item())], float(sc.item()), "l2r") for idx, sc in zip(chosen, best_scores)]

    def _beam_search(
        self,
        src: List[FloatTensor],
        src_mask: List[Tensor],
        input_ids: Tensor,
        beam_scorer: BeamSearchScorer,
        beam_size: int,
        max_len: int,
        temperature: float,
    ) -> Tuple[List[Tensor], FloatTensor]:
        device = input_ids.device
        batch_size, cur_len = input_ids.shape
        beam_scores = torch.zeros(batch_size, dtype=torch.float32, device=device)

        src = list(src)
        src_mask = list(src_mask)

        while cur_len < max_len and not beam_scorer.is_done():
            next_token_logits = (
                self.transform(src, src_mask, input_ids)[0][:, -1, :].float() / temperature
            )
            next_token_scores = F.log_softmax(next_token_logits, dim=-1)
            next_token_scores = next_token_scores + beam_scores[:, None].expand_as(
                next_token_scores
            )

            reshape_size = next_token_scores.shape[0] // batch_size
            next_token_scores = rearrange(
                next_token_scores, "(b m) v -> b (m v)", m=reshape_size
            )
            next_token_scores, next_tokens = torch.topk(
                next_token_scores, 2 * beam_size, dim=1
            )

            vocab_size = len(vocab)
            next_indices = torch.div(next_tokens, vocab_size, rounding_mode="floor")
            next_tokens = next_tokens % vocab_size

            if cur_len == 1:
                input_ids = repeat(input_ids, "b l -> (b m) l", m=beam_size)
                src = [repeat(s, "b ... -> (b m) ...", m=beam_size) for s in src]
                src_mask = [repeat(m, "b ... -> (b m) ...", m=beam_size) for m in src_mask]

            beam_scores, beam_next_tokens, beam_idx = beam_scorer.process(
                input_ids=input_ids,
                next_scores=next_token_scores,
                next_tokens=next_tokens,
                next_indices=next_indices,
            )
            input_ids = torch.cat(
                (input_ids[beam_idx, :], beam_next_tokens.unsqueeze(-1)), dim=-1
            )
            cur_len += 1

        return beam_scorer.finalize(input_ids, beam_scores)

    def _rate(
        self,
        src: List[FloatTensor],
        src_mask: List[Tensor],
        tgt: Tensor,
        out: Tensor,
        alpha: float,
        temperature: float,
    ) -> FloatTensor:
        b = tgt.shape[0]
        out_hat = self.transform(src, src_mask, tgt)[0].float() / temperature
        loss = ce_loss(out_hat, out, reduction="none")
        loss = rearrange(loss, "(b l) -> b l", b=b)
        penalty = (tgt != vocab.PAD_IDX).sum(dim=1).clamp(min=1).float() ** alpha
        return -torch.sum(loss, dim=1) / penalty
