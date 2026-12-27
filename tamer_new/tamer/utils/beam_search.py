from typing import List, Tuple

import torch
from torch import FloatTensor, LongTensor, Tensor

from tamer.datamodule import vocab


class BeamHypotheses:
    def __init__(self, num_beams: int, length_penalty: float, early_stopping: bool):
        self.length_penalty = length_penalty
        self.early_stopping = early_stopping
        self.num_beams = num_beams
        self.beams: List[Tuple[float, Tensor]] = []
        self.worst_score = 1e9

    def __len__(self) -> int:
        return len(self.beams)

    def add(self, hyp: Tensor, sum_logprobs: float) -> None:
        score = sum_logprobs / (max(1, hyp.shape[-1]) ** self.length_penalty)
        if len(self) < self.num_beams or score > self.worst_score:
            self.beams.append((score, hyp))
            if len(self) > self.num_beams:
                sorted_next = sorted((s, idx) for idx, (s, _) in enumerate(self.beams))
                del self.beams[sorted_next[0][1]]
                self.worst_score = sorted_next[1][0]
            else:
                self.worst_score = min(score, self.worst_score)

    def is_done(self, best_sum_logprobs: float, cur_len: int) -> bool:
        if len(self) < self.num_beams:
            return False
        if self.early_stopping:
            return True
        cur_score = best_sum_logprobs / (max(1, cur_len) ** self.length_penalty)
        return self.worst_score >= cur_score


class BeamSearchScorer:
    def __init__(
        self,
        batch_size: int,
        beam_size: int,
        alpha: float,
        do_early_stopping: bool,
        device: torch.device,
    ) -> None:
        self.batch_size = batch_size
        self.beam_size = beam_size
        self.alpha = alpha
        self.device = device

        self._beam_hyps = [
            BeamHypotheses(beam_size, alpha, do_early_stopping)
            for _ in range(batch_size)
        ]
        self._done = torch.zeros(batch_size, dtype=torch.bool, device=device)

    def is_done(self) -> bool:
        return bool(self._done.all().item())

    def process(
        self,
        input_ids: LongTensor,
        next_scores: FloatTensor,
        next_tokens: LongTensor,
        next_indices: LongTensor,
    ) -> Tuple[FloatTensor, LongTensor, LongTensor]:
        next_beam_scores = torch.zeros(
            (self.batch_size, self.beam_size),
            dtype=next_scores.dtype,
            device=self.device,
        )
        next_beam_tokens = torch.zeros(
            (self.batch_size, self.beam_size),
            dtype=next_tokens.dtype,
            device=self.device,
        )
        next_beam_indices = torch.zeros(
            (self.batch_size, self.beam_size),
            dtype=next_indices.dtype,
            device=self.device,
        )

        for batch_idx, beam_hyp in enumerate(self._beam_hyps):
            if self._done[batch_idx]:
                next_beam_scores[batch_idx, :] = 0
                next_beam_tokens[batch_idx, :] = vocab.PAD_IDX
                next_beam_indices[batch_idx, :] = batch_idx * self.beam_size
                continue

            beam_idx = 0
            for beam_token_rank, (next_score, next_token, next_index) in enumerate(
                zip(
                    next_scores[batch_idx],
                    next_tokens[batch_idx],
                    next_indices[batch_idx],
                )
            ):
                batch_beam_idx = batch_idx * self.beam_size + int(next_index.item())
                first_tok = int(input_ids[batch_beam_idx][0].item())
                tok_val = int(next_token.item())
                l2r_done = first_tok == vocab.SOS_IDX and tok_val == vocab.EOS_IDX
                r2l_done = first_tok == vocab.EOS_IDX and tok_val == vocab.SOS_IDX

                if l2r_done or r2l_done:
                    if beam_token_rank >= self.beam_size:
                        continue
                    beam_hyp.add(input_ids[batch_beam_idx].clone(), float(next_score.item()))
                else:
                    next_beam_scores[batch_idx, beam_idx] = next_score
                    next_beam_tokens[batch_idx, beam_idx] = next_token
                    next_beam_indices[batch_idx, beam_idx] = batch_beam_idx
                    beam_idx += 1

                if beam_idx == self.beam_size:
                    break

            assert beam_idx == self.beam_size
            self._done[batch_idx] = beam_hyp.is_done(
                best_sum_logprobs=float(next_beam_scores[batch_idx].max().item()),
                cur_len=input_ids.shape[-1],
            )

        return (
            next_beam_scores.view(-1),
            next_beam_tokens.view(-1),
            next_beam_indices.view(-1),
        )

    def finalize(
        self,
        input_ids: LongTensor,
        final_scores: FloatTensor,
    ) -> Tuple[List[Tensor], FloatTensor]:
        for batch_idx, beam_hyp in enumerate(self._beam_hyps):
            if self._done[batch_idx]:
                continue
            for beam_id in range(self.beam_size):
                batch_beam_idx = batch_idx * self.beam_size + beam_id
                beam_hyp.add(
                    input_ids[batch_beam_idx].clone(),
                    float(final_scores[batch_beam_idx].item()),
                )

        all_hyps: List[Tensor] = []
        scores = torch.zeros(
            self.batch_size * self.beam_size, dtype=torch.float32, device=self.device
        )
        for beam_hyp in self._beam_hyps:
            for score, seq in beam_hyp.beams:
                scores[len(all_hyps)] = score
                all_hyps.append(seq[1:])
        return all_hyps, scores
