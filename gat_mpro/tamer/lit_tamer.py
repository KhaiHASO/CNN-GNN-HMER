from collections import Counter
import json
from typing import List

import editdistance
import lightning.pytorch as pl
import torch
import torch.optim as optim
from torch import FloatTensor, Tensor

from tamer.datamodule import Batch, vocab
from tamer.model.tamer import TAMER
from tamer.utils.utils import (
    ExpRateRecorder,
    Hypothesis,
    ce_loss,
    compute_sequence_metrics,
    to_bi_tgt_out,
    to_struct_output,
)


class LitTAMER(pl.LightningModule):
    def __init__(
        self,
        d_model: int = 256,
        # encoder
        growth_rate: int = 24,
        num_layers: int = 16,
        # decoder
        nhead: int = 8,
        num_decoder_layers: int = 3,
        dim_feedforward: int = 1024,
        dropout: float = 0.3,
        dc: int = 32,
        cross_coverage: bool = True,
        self_coverage: bool = True,
        # GAT-MPro (Local-Axial Dynamic GATv2 + 2D Relative Bias + Zero-Init Gate)
        use_gat: bool = True,
        gat_num_layers: int = 1,
        gat_num_heads: int = 4,
        gat_dropout: float = 0.2,
        gat_topology: str = "local_axial",
        gat_use_relative_bias: bool = True,
        gat_max_rel_dist: int = 8,
        # beam search
        beam_size: int = 10,
        max_len: int = 150,
        alpha: float = 1.0,
        early_stopping: bool = False,
        temperature: float = 1.0,
        # training
        learning_rate: float = 1.0,
        patience: int = 20,
        milestones: List[int] = [300, 350],
        vocab_size: int = 113,
        val_beam_start_epoch: int = 300,
        override_milestones_on_resume: bool = False,
    ):
        super().__init__()
        self.save_hyperparameters()

        self.tamer_model = TAMER(
            d_model=d_model,
            growth_rate=growth_rate,
            num_layers=num_layers,
            nhead=nhead,
            num_decoder_layers=num_decoder_layers,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            dc=dc,
            cross_coverage=cross_coverage,
            self_coverage=self_coverage,
            vocab_size=vocab_size,
            use_gat=use_gat,
            gat_num_layers=gat_num_layers,
            gat_num_heads=gat_num_heads,
            gat_dropout=gat_dropout,
            gat_topology=gat_topology,
            gat_use_relative_bias=gat_use_relative_bias,
            gat_max_rel_dist=gat_max_rel_dist,
        )

        self.exprate_recorder = ExpRateRecorder()
        self._test_step_outputs: List[tuple] = []
        # Keep CLI-provided schedule flags outside hparams so checkpoint restore cannot overwrite them
        self._cli_override_milestones = bool(override_milestones_on_resume)
        self._cli_milestones = list(milestones)
        self._cli_val_beam_start_epoch = int(val_beam_start_epoch)

    def forward(self, img: FloatTensor, img_mask: Tensor, tgt: Tensor):
        return self.tamer_model(img, img_mask, tgt)

    def training_step(self, batch: Batch, batch_idx: int):
        tgt, out = to_bi_tgt_out(batch.indices, self.device)
        struct_out, _ = to_struct_output(batch.indices, self.device)
        out_hat, sim = self(batch.imgs, batch.mask, tgt)

        loss = ce_loss(out_hat, out)
        struct_loss = ce_loss(sim, struct_out, ignore_idx=-1)
        total = loss + struct_loss

        bsz = len(batch)
        self.log("train_loss", loss, on_step=False, on_epoch=True, batch_size=bsz, sync_dist=True)
        self.log("train/struct_loss", struct_loss, on_step=False, on_epoch=True, batch_size=bsz, sync_dist=True)
        self.log("train/total_loss", total, on_step=False, on_epoch=True, prog_bar=True, batch_size=bsz, sync_dist=True)

        # Track residual gate opening magnitude for thesis analysis
        if self.tamer_model.encoder.gat is not None:
            for li, gate in enumerate(self.tamer_model.encoder.gat.gates):
                self.log(
                    f"gat/gate_abs_mean_L{li}",
                    gate.detach().tanh().abs().mean(),
                    on_step=False,
                    on_epoch=True,
                    batch_size=bsz,
                    sync_dist=True,
                )
        return total

    def validation_step(self, batch: Batch, batch_idx: int):
        tgt, out = to_bi_tgt_out(batch.indices, self.device)
        struct_out, _ = to_struct_output(batch.indices, self.device)
        out_hat, sim = self(batch.imgs, batch.mask, tgt)

        loss = ce_loss(out_hat, out)
        struct_loss = ce_loss(sim, struct_out, ignore_idx=-1)
        bsz = len(batch)
        self.log("val_loss", loss, on_step=False, on_epoch=True, prog_bar=True, batch_size=bsz, sync_dist=True)
        self.log("val/struct_loss", struct_loss, on_step=False, on_epoch=True, prog_bar=True, batch_size=bsz, sync_dist=True)

        if self.current_epoch < self._cli_val_beam_start_epoch:
            self.log(
                "val_ExpRate",
                torch.tensor(0.0, device=self.device),
                prog_bar=True,
                on_step=False,
                on_epoch=True,
                batch_size=bsz,
                sync_dist=True,
            )
            return

        hyps = self.approximate_joint_search(batch.imgs, batch.mask)
        self.exprate_recorder.update([h.seq for h in hyps], batch.indices)
        self.log(
            "val_ExpRate",
            self.exprate_recorder,
            prog_bar=True,
            on_step=False,
            on_epoch=True,
        )

    def on_test_epoch_start(self) -> None:
        self._test_step_outputs = []
        self.exprate_recorder.reset()

    def test_step(self, batch: Batch, batch_idx: int):
        hyps = self.approximate_joint_search(batch.imgs, batch.mask)
        self.exprate_recorder.update([h.seq for h in hyps], batch.indices)
        gts = [vocab.indices2words(ind) for ind in batch.indices]
        preds = [vocab.indices2words(h.seq) for h in hyps]
        self._test_step_outputs.append((batch.img_bases, preds, gts))

    def on_test_epoch_end(self) -> None:
        all_preds, all_gts = [], []
        predictions_dict, errors_dict = {}, {}
        for img_bases, preds, gts in self._test_step_outputs:
            for img_base, pred, gt in zip(img_bases, preds, gts):
                d = int(editdistance.eval(pred, gt))
                rec = {"gt": " ".join(gt), "pred": " ".join(pred), "dist": d}
                predictions_dict[img_base] = rec
                if d > 0:
                    errors_dict[img_base] = rec
                all_preds.append(pred)
                all_gts.append(gt)

        metrics = compute_sequence_metrics(all_preds, all_gts)
        self.log("test/ExpRate", metrics["ExpRate"])
        self.log("test/MED", metrics["MED"])
        self.log("test/TER", metrics["TER"])
        self.log("test/NED", metrics["NED"])
        print(
            f"[TEST] N={metrics['n']} | ExpRate={metrics['ExpRate']*100:.2f}% | "
            f"<=1={metrics['ExpRate_le1']*100:.2f}% | <=2={metrics['ExpRate_le2']*100:.2f}% | "
            f"MED={metrics['MED']:.4f} | TER={metrics['TER']*100:.2f}% | NED={metrics['NED']:.4f}"
        )

        with open("predictions.json", "w", encoding="utf-8") as f:
            json.dump(predictions_dict, f, ensure_ascii=False, indent=2)
        with open("errors.json", "w", encoding="utf-8") as f:
            json.dump(errors_dict, f, ensure_ascii=False, indent=2)
        with open("metrics.json", "w", encoding="utf-8") as f:
            json.dump(metrics, f, ensure_ascii=False, indent=2)

    def on_train_start(self) -> None:
        self.hparams.val_beam_start_epoch = self._cli_val_beam_start_epoch
        if self._cli_override_milestones and self.trainer.lr_scheduler_configs:
            new_ms = list(self._cli_milestones)
            self.hparams.milestones = new_ms
            self.hparams.override_milestones_on_resume = True
            for cfg in self.trainer.lr_scheduler_configs:
                sched = cfg.scheduler
                if isinstance(sched, optim.lr_scheduler.MultiStepLR):
                    sched.milestones = Counter(new_ms)
                    # Sync LR immediately if current_epoch has already reached/passed any new milestone
                    passed = sum(1 for m in new_ms if sched.last_epoch >= m)
                    new_lrs = [base * (sched.gamma ** passed) for base in sched.base_lrs]
                    for pg, new_lr in zip(sched.optimizer.param_groups, new_lrs):
                        pg["lr"] = new_lr
                    sched._last_lr = new_lrs
                    if self.trainer.global_rank == 0:
                        print(
                            f"[LR] Overrode MultiStepLR milestones -> {new_ms} "
                            f"(current_epoch={self.current_epoch}, last_epoch={sched.last_epoch}, "
                            f"lr={sched.get_last_lr()}, val_beam_start_epoch={self._cli_val_beam_start_epoch})"
                        )

    def approximate_joint_search(
        self, img: FloatTensor, mask: Tensor
    ) -> List[Hypothesis]:
        return self.tamer_model.beam_search(img, mask, **self.hparams)

    def configure_optimizers(self):
        optimizer = optim.Adadelta(
            self.parameters(),
            lr=self.hparams.learning_rate,
            eps=1e-6,
            weight_decay=1e-4,
        )
        scheduler = optim.lr_scheduler.MultiStepLR(
            optimizer, milestones=self.hparams.milestones, gamma=0.1
        )
        return {"optimizer": optimizer, "lr_scheduler": scheduler}
