import os
import sys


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
    """Upload config YAML, best checkpoint, and periodic last checkpoint to MLflow/DagsHub."""

    def __init__(self, save_last_every_n_epochs: int = 25):
        super().__init__()
        self.save_last_every_n_epochs = int(save_last_every_n_epochs)
        self.last_uploaded_best = None
        self.last_uploaded_mtime = None

    def _mlflow_loggers(self, trainer):
        loggers = getattr(trainer, "loggers", None) or ([trainer.logger] if trainer.logger else [])
        return [lg for lg in loggers if isinstance(lg, MLFlowLogger)]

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

    def on_validation_end(self, trainer, pl_module):
        if trainer.global_rank != 0:
            return
        ckpt_cb = next(
            (cb for cb in trainer.callbacks if cb.__class__.__name__ == "ModelCheckpoint"),
            None,
        )
        if not ckpt_cb or not ckpt_cb.best_model_path:
            return
        best = ckpt_cb.best_model_path
        if not os.path.exists(best):
            return
        mtime = os.path.getmtime(best)
        if best == self.last_uploaded_best and mtime == self.last_uploaded_mtime:
            return
        for lg in self._mlflow_loggers(trainer):
            if lg.run_id:
                try:
                    lg.experiment.log_artifact(lg.run_id, best, artifact_path="checkpoints")
                    self.last_uploaded_best = best
                    self.last_uploaded_mtime = mtime
                    print(f"[MLflow] Uploaded best checkpoint: {best}")
                except Exception as exc:
                    print(f"[MLflow] Failed to upload best checkpoint: {exc}")

    def on_train_epoch_end(self, trainer, pl_module):
        if trainer.global_rank != 0 or self.save_last_every_n_epochs <= 0:
            return
        epoch_1 = trainer.current_epoch + 1
        if epoch_1 % self.save_last_every_n_epochs != 0:
            return
        ckpt_cb = next(
            (cb for cb in trainer.callbacks if cb.__class__.__name__ == "ModelCheckpoint"),
            None,
        )
        if not ckpt_cb or not getattr(ckpt_cb, "last_model_path", None):
            return
        last_path = ckpt_cb.last_model_path
        if not os.path.exists(last_path):
            return
        for lg in self._mlflow_loggers(trainer):
            if lg.run_id:
                try:
                    lg.experiment.log_artifact(lg.run_id, last_path, artifact_path="checkpoints_last")
                    print(f"[MLflow] Uploaded periodic last checkpoint (epoch {epoch_1})")
                except Exception as exc:
                    print(f"[MLflow] Failed to upload last checkpoint: {exc}")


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
            "callbacks": [MLflowArtifactCallback(save_last_every_n_epochs=25)],
        },
    )


if __name__ == "__main__":
    cli_main()
