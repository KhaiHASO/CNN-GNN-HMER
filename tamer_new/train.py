from collections import Counter
import os
import sys
import yaml


def _setup_mlflow_env() -> str:
    """Configure DagsHub MLflow when env credentials exist; otherwise use local SQLite store."""
    uri = os.environ.get("MLFLOW_TRACKING_URI", "").strip()
    token = os.environ.get("DAGSHUB_USER_TOKEN", "").strip() or os.environ.get("DAGSHUB_TOKEN", "").strip()
    if uri and token:
        os.environ.setdefault("MLFLOW_TRACKING_USERNAME", os.environ.get("DAGSHUB_USERNAME", "KhaiHASO"))
        os.environ["MLFLOW_TRACKING_PASSWORD"] = token
        print(f"[MLflow] Using remote tracking URI: {uri}")
        return uri
    if not uri:
        local_uri = f"sqlite:///{os.path.abspath('mlflow.db')}"
        os.environ["MLFLOW_TRACKING_URI"] = local_uri
        print(f"[MLflow] No DagsHub token detected -> using local SQLite store: {local_uri}")
        return local_uri
    return uri


# Must run before importing MLFlowLogger because its default tracking_uri is evaluated at import time
_TRACKING_URI = _setup_mlflow_env()

import lightning.pytorch as pl
import torch
from lightning.pytorch.callbacks import Callback
from lightning.pytorch.cli import LightningCLI
from lightning.pytorch.loggers import MLFlowLogger

from tamer.datamodule import HMEDatamodule
from tamer.lit_tamer import LitTAMER


def _find_config_path() -> str | None:
    for i, arg in enumerate(sys.argv):
        if arg == "--config" and i + 1 < len(sys.argv):
            return sys.argv[i + 1]
        if arg.startswith("--config="):
            return arg.split("=", 1)[1]
    return None


class MLflowArtifactCallback(Callback):
    """Upload config YAML, ALL best checkpoints (val_loss & val_ExpRate), and periodic last.ckpt."""

    def __init__(self, save_last_every_n_epochs: int = 5):
        super().__init__()
        self.save_last_every_n_epochs = int(save_last_every_n_epochs)
        self.last_uploaded_best: dict[int, tuple[str, float]] = {}

    def _mlflow_loggers(self, trainer):
        loggers = getattr(trainer, "loggers", None) or ([trainer.logger] if trainer.logger else [])
        return [lg for lg in loggers if isinstance(lg, MLFlowLogger)]

    def _checkpoint_callbacks(self, trainer):
        return [cb for cb in trainer.callbacks if cb.__class__.__name__ == "ModelCheckpoint"]

    def _upload_best_checkpoints(self, trainer):
        if trainer.global_rank != 0:
            return
        loggers = self._mlflow_loggers(trainer)
        if not loggers:
            return
        for idx, cb in enumerate(self._checkpoint_callbacks(trainer)):
            best = getattr(cb, "best_model_path", "") or ""
            if not best or not os.path.exists(best):
                continue
            mtime = os.path.getmtime(best)
            prev = self.last_uploaded_best.get(idx)
            if prev == (best, mtime):
                continue
            for lg in loggers:
                if lg.run_id:
                    try:
                        lg.experiment.log_artifact(lg.run_id, best, artifact_path="checkpoints")
                        self.last_uploaded_best[idx] = (best, mtime)
                        monitor = getattr(cb, "monitor", "unknown")
                        print(f"[MLflow] Uploaded best checkpoint ({monitor}): {best}")
                    except Exception as exc:
                        print(f"[MLflow] Failed to upload best checkpoint ({best}): {exc}")

    def _save_and_upload_last(self, trainer, tag: str):
        """Explicitly save last.ckpt across ALL DDP ranks, bypassing Lightning's save_last freeze quirk."""
        last_dir = os.path.abspath("checkpoints_direct")
        os.makedirs(last_dir, exist_ok=True)
        last_path = os.path.join(last_dir, "last.ckpt")
        try:
            # Must be called on ALL ranks in DDP to avoid deadlock
            trainer.save_checkpoint(last_path)
        except Exception as exc:
            if trainer.global_rank == 0:
                print(f"[MLflow] Failed to save direct last.ckpt ({tag}): {exc}")
            return
        if trainer.global_rank != 0 or not os.path.exists(last_path):
            return
        for lg in self._mlflow_loggers(trainer):
            if lg.run_id:
                try:
                    lg.experiment.log_artifact(lg.run_id, last_path, artifact_path="checkpoints_last")
                    print(f"[MLflow] Uploaded direct last.ckpt ({tag}, current_epoch={trainer.current_epoch})", flush=True)
                except Exception as exc:
                    print(f"[MLflow] Failed to upload direct last.ckpt: {exc}")

    def on_fit_start(self, trainer, pl_module):
        if trainer.global_rank != 0:
            return
        cfg_path = _find_config_path()
        if not cfg_path or not os.path.exists(cfg_path):
            return
        for lg in self._mlflow_loggers(trainer):
            if lg.run_id:
                try:
                    lg.experiment.log_artifact(lg.run_id, cfg_path, artifact_path="config")
                    print(f"[MLflow] Logged config: {cfg_path}")
                except Exception as exc:
                    print(f"[MLflow] Failed to log config: {exc}")

    def _read_cli_model_overrides(self) -> dict:
        overrides: dict = {}
        cfg_path = _find_config_path()
        if cfg_path and os.path.exists(cfg_path):
            with open(cfg_path, "r", encoding="utf-8") as f:
                data = yaml.safe_load(f) or {}
            if isinstance(data.get("model"), dict):
                overrides.update(data["model"])
        # Also apply explicit --model.<k>=<v> flags from sys.argv
        args = sys.argv[1:]
        i = 0
        while i < len(args):
            a = args[i]
            if a.startswith("--model."):
                if "=" in a:
                    k, v = a[len("--model.") :].split("=", 1)
                    i += 1
                else:
                    k = a[len("--model.") :]
                    v = args[i + 1] if i + 1 < len(args) else ""
                    i += 2
                try:
                    overrides[k] = yaml.safe_load(v)
                except Exception:
                    overrides[k] = v
                continue
            i += 1
        return overrides

    def on_train_start(self, trainer, pl_module):
        cfg_model = self._read_cli_model_overrides()
        if "val_beam_start_epoch" in cfg_model:
            vb = int(cfg_model["val_beam_start_epoch"])
            pl_module._cli_val_beam_start_epoch = vb
            pl_module.hparams.val_beam_start_epoch = vb
        if cfg_model.get("override_milestones_on_resume") and "milestones" in cfg_model:
            new_ms = [int(x) for x in cfg_model["milestones"]]
            pl_module._cli_override_milestones = True
            pl_module._cli_milestones = new_ms
            pl_module.hparams.milestones = new_ms
            pl_module.hparams.override_milestones_on_resume = True
            for cfg in trainer.lr_scheduler_configs:
                sched = cfg.scheduler
                if hasattr(sched, "milestones") and hasattr(sched, "base_lrs"):
                    sched.milestones = Counter(new_ms)
                    passed = sum(1 for m in new_ms if sched.last_epoch >= m)
                    new_lrs = [base * (sched.gamma ** passed) for base in sched.base_lrs]
                    for pg, new_lr in zip(sched.optimizer.param_groups, new_lrs):
                        pg["lr"] = new_lr
                    sched._last_lr = new_lrs
                    if trainer.global_rank == 0:
                        print(
                            f"[LR] Overrode MultiStepLR milestones -> {new_ms} "
                            f"(current_epoch={trainer.current_epoch}, last_epoch={sched.last_epoch}, "
                            f"lr={sched.get_last_lr()}, val_beam_start_epoch={pl_module._cli_val_beam_start_epoch})",
                            flush=True,
                        )

    def on_validation_end(self, trainer, pl_module):
        self._upload_best_checkpoints(trainer)

    def on_train_epoch_start(self, trainer, pl_module):
        self._upload_best_checkpoints(trainer)

    def on_train_epoch_end(self, trainer, pl_module):
        if self.save_last_every_n_epochs <= 0:
            return
        epoch_1 = trainer.current_epoch + 1
        if epoch_1 % self.save_last_every_n_epochs != 0:
            return
        self._save_and_upload_last(trainer, f"epoch {epoch_1}")

    def on_fit_end(self, trainer, pl_module):
        self._upload_best_checkpoints(trainer)
        self._save_and_upload_last(trainer, f"fit_end epoch {trainer.current_epoch}")


def cli_main():
    if torch.cuda.is_available():
        torch.set_float32_matmul_precision("high")
    # Ensure jsonargparse passes explicit tracking_uri when YAML leaves it omitted
    if not any("tracking_uri" in a for a in sys.argv):
        sys.argv.append(f"--trainer.logger.init_args.tracking_uri={_TRACKING_URI}")
    strategy = (
        "ddp_find_unused_parameters_true"
        if torch.cuda.is_available() and torch.cuda.device_count() > 1
        else "auto"
    )
    LightningCLI(
        LitTAMER,
        HMEDatamodule,
        save_config_callback=None,
        trainer_defaults={
            "strategy": strategy,
            "callbacks": [MLflowArtifactCallback(save_last_every_n_epochs=5)],
        },
    )


if __name__ == "__main__":
    cli_main()
