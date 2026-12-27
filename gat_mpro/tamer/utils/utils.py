from typing import List, Optional, Tuple, Union

import editdistance
import torch
import torch.nn.functional as F
from einops import rearrange
from torch import LongTensor, Tensor
from torchmetrics import Metric

from tamer.datamodule import vocab
from tamer.datamodule.latex2gtd import to_struct


class Hypothesis:
    def __init__(self, seq_tensor: Tensor, score: float, direction: str) -> None:
        assert direction in {"l2r", "r2l"}
        raw_seq = seq_tensor.tolist()
        self.seq: List[int] = raw_seq[::-1] if direction == "r2l" else raw_seq
        self.score: float = float(score)

    def __len__(self) -> int:
        return len(self.seq) if self.seq else 1

    def __str__(self) -> str:
        return f"seq: {self.seq}, score: {self.score}"


class ExpRateRecorder(Metric):
    def __init__(self):
        super().__init__()
        self.add_state("total_line", default=torch.tensor(0.0), dist_reduce_fx="sum")
        self.add_state("rec", default=torch.tensor(0.0), dist_reduce_fx="sum")

    def update(self, indices_hat: List[List[int]], indices: List[List[int]]) -> None:
        for pred, truth in zip(indices_hat, indices):
            if vocab.indices2label(pred) == vocab.indices2label(truth):
                self.rec += 1
            self.total_line += 1

    def compute(self) -> Tensor:
        denom = self.total_line.clamp(min=1.0)
        return self.rec / denom


def ce_loss(
    output_hat: Tensor,
    output: Tensor,
    ignore_idx: int = vocab.PAD_IDX,
    reduction: str = "mean",
) -> Tensor:
    flat_hat = rearrange(output_hat, "b l e -> (b l) e").float()
    flat = rearrange(output, "b l -> (b l)")
    return F.cross_entropy(flat_hat, flat, ignore_index=ignore_idx, reduction=reduction)


def compute_sequence_metrics(
    preds: List[List[str]], gts: List[List[str]]
) -> dict:
    n = max(1, len(gts))
    dists = [int(editdistance.eval(p, g)) for p, g in zip(preds, gts)]
    total_gt_tokens = max(1, sum(len(g) for g in gts))
    ned_sum = sum(d / max(1, len(g), len(p)) for d, p, g in zip(dists, preds, gts))
    return {
        "n": len(gts),
        "ExpRate": sum(1 for d in dists if d == 0) / n,
        "ExpRate_le1": sum(1 for d in dists if d <= 1) / n,
        "ExpRate_le2": sum(1 for d in dists if d <= 2) / n,
        "MED": sum(dists) / n,
        "TER": sum(dists) / total_gt_tokens,
        "NED": ned_sum / n,
    }


def to_tgt_output(
    tokens: Union[List[List[int]], List[Tensor]],
    direction: str,
    device: torch.device,
    pad_to_len: Optional[int] = None,
) -> Tuple[LongTensor, LongTensor]:
    assert direction in {"l2r", "r2l"}

    if isinstance(tokens[0], list):
        tok_tensors = [torch.tensor(t, dtype=torch.long) for t in tokens]
    else:
        tok_tensors = [t.to(dtype=torch.long) for t in tokens]

    if direction == "l2r":
        start_w, stop_w = vocab.SOS_IDX, vocab.EOS_IDX
    else:
        tok_tensors = [torch.flip(t, dims=[0]) for t in tok_tensors]
        start_w, stop_w = vocab.EOS_IDX, vocab.SOS_IDX

    batch_size = len(tok_tensors)
    lens = [len(t) for t in tok_tensors]
    length = max(lens) + 1
    if pad_to_len is not None:
        length = max(length, pad_to_len)

    tgt = torch.full(
        (batch_size, length), fill_value=vocab.PAD_IDX, dtype=torch.long, device=device
    )
    out = torch.full(
        (batch_size, length), fill_value=vocab.PAD_IDX, dtype=torch.long, device=device
    )

    for i, token in enumerate(tok_tensors):
        tok_dev = token.to(device)
        tgt[i, 0] = start_w
        tgt[i, 1 : (1 + lens[i])] = tok_dev
        out[i, : lens[i]] = tok_dev
        out[i, lens[i]] = stop_w

    return tgt, out


def to_bi_tgt_out(
    tokens: List[List[int]], device: torch.device
) -> Tuple[LongTensor, LongTensor]:
    l2r_tgt, l2r_out = to_tgt_output(tokens, "l2r", device)
    r2l_tgt, r2l_out = to_tgt_output(tokens, "r2l", device)
    return torch.cat((l2r_tgt, r2l_tgt), dim=0), torch.cat((l2r_out, r2l_out), dim=0)


def to_struct_output(
    indices: Union[List[List[int]], List[Tensor]],
    device: torch.device,
) -> Tuple[LongTensor, Tensor]:
    raw_indices = [t.tolist() if isinstance(t, Tensor) else t for t in indices]

    structs = []
    illegal = []
    for seq in raw_indices:
        try:
            words = vocab.indices2words(seq)
            structs.append(to_struct(words))
            illegal.append(False)
        except (AssertionError, IndexError):
            structs.append([-1 for _ in seq])
            illegal.append(True)

    batch_size = len(structs)
    lens = [len(r) for r in structs]
    length = max(lens) + 1

    l2r_out = torch.full(
        (batch_size, length), fill_value=-1, dtype=torch.long, device=device
    )
    r2l_out = torch.full(
        (batch_size, length), fill_value=-1, dtype=torch.long, device=device
    )

    for i, struct in enumerate(structs):
        l2r_out[i, : lens[i]] = torch.tensor(struct, dtype=torch.long, device=device)
        l2r_out[i, lens[i]] = lens[i] - 1
        r2l_out[i, : lens[i]] = torch.tensor(
            [lens[i] - p - 1 if p != -1 else -1 for p in reversed(struct)],
            dtype=torch.long,
            device=device,
        )
        r2l_out[i, lens[i]] = lens[i] - 1

    out = torch.cat((l2r_out, r2l_out), dim=0)
    return out, torch.tensor(illegal, dtype=torch.bool, device=device)
