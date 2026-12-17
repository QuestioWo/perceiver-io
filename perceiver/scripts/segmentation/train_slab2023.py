"""Train the 2023 dissertation model (Perceiver IO over 4-slice slabs) on the 2023 co-registered data.

Variants (--variant), all with the final 2023 full-scan slab range (slices 40-180 of the 220-slice template):
  legacy  DISSERTATION_BASELINE_2023 with learned per-voxel output queries, the 2023 image/label misalignment
          (inputs read 40 slices too high) and the 2023 train split (first 70% of imagesTr: 168 scans, all CT)
  fixed   the same with the misalignment fixed
  modern  fixed + the current defaults (usable attention widths, input-conditioned queries, dropout 0.1),
          trained on all 240 training scans (CT and MRI)

Trained to convergence like the 2023 model ("until it appeared it converged", constant LR): early stopping once the
validation Dice has not improved by --min-delta for --patience validations (every --val-every-steps steps), with
--max-hours of training time as a cap (Lightning's Timer). Both keep their state in the checkpoint, so they survive
pauses.
SIGTERM saves <run_dir>/last.ckpt and exits 3; running again resumes from it. Progress goes to
<run_dir>/metrics.jsonl ({"it": step, ...}) and TensorBoard (<run_dir>/tb).

    python -m perceiver.scripts.segmentation.train_slab2023 --data-dir /mnt/d/datasets/amos22_slab2023 \\
        --run-dir /mnt/d/ml_runs/perceiver-amos/slab2023_legacy --variant legacy
"""

import argparse
import json
import os
import signal
import sys
import time
from dataclasses import fields

import numpy as np
import pytorch_lightning as pl
import torch
from pytorch_lightning.callbacks import Callback, EarlyStopping, Timer
from pytorch_lightning.loggers import TensorBoardLogger
from pytorch_lightning.utilities.exceptions import SIGTERMException
from torch.utils.data import DataLoader, Dataset

from perceiver.data.segmentation import miccai
from perceiver.data.segmentation.common import lift_transform
from perceiver.model.segmentation.segmentation import (
    LitSegmentationMapper,
    SegmentationDecoderConfig,
    SegmentationEncoderConfig,
)
from perceiver.scripts.segmentation.mapper import DISSERTATION_BASELINE_2023, current_default_parameters

FULL_SCAN = {"model.slabs_start": 40, "model.slabs_depth": miccai.IMAGE_SIZE[0] - 80, "model.slabs_size": 4}
VARIANTS = {
    "legacy": dict(DISSERTATION_BASELINE_2023, **FULL_SCAN, **{"model.decoder.query_mode": "learned",
                                                               "model.legacy_input_offset_bug": True}),
    "fixed": dict(DISSERTATION_BASELINE_2023, **FULL_SCAN, **{"model.decoder.query_mode": "learned"}),
    "modern": dict(current_default_parameters, **FULL_SCAN),
}
TRAIN_SPLIT = {"legacy": "2023", "fixed": "2023", "modern": "all"}


class SlabMapper(LitSegmentationMapper):
    """The 2023 module with the optimiser train.sh gave it on the command line (AdamW, lr 5e-4, eps 6.2e-5)."""

    def configure_optimizers(self):
        return torch.optim.AdamW(self.parameters(), lr=5e-4, eps=6.2e-5)


def build_model(params):
    enc_names = {f.name for f in fields(SegmentationEncoderConfig)}
    dec_names = {f.name for f in fields(SegmentationDecoderConfig)}
    enc, dec, top = {}, {}, {}
    for k, v in params.items():
        parts = k.split(".")
        if parts[:2] == ["model", "encoder"]:
            assert parts[2] in enc_names, k
            enc[parts[2]] = v
        elif parts[:2] == ["model", "decoder"]:
            assert parts[2] in dec_names, k
            dec[parts[2]] = v
        else:
            top[parts[1]] = v
    return SlabMapper(SegmentationEncoderConfig(**enc), SegmentationDecoderConfig(**dec), **top)


class LazyScans(Dataset):
    """MICCAIDataset without loading every scan into RAM up front (one scan is read per item)."""

    def __init__(self, loaders, transform):
        self.loaders, self.transform = loaders, transform

    def __len__(self):
        return len(self.loaders)

    def __getitem__(self, i):
        item = self.loaders[i]()
        return self.transform({"image": item["image"], "label": item["label"]})


def datasets(data_dir, split, n_val):
    loader = miccai.MICCAILoader(data_dir, False, 0)  # CT and MRI (the final 2023 model was trained on both)
    train = loader.data["train"]
    if split == "2023":
        train = train[: int(len(train) * (miccai.MICCAILoader.TRAIN_SIZE / 100))]  # get_split("train")
    val_all = loader.data["val"]
    val = [val_all[i] for i in np.linspace(0, len(val_all) - 1, n_val).round().astype(int)]
    tf = lift_transform(*miccai.miccai_transform(True, random_crop=None, normalize=True))
    return LazyScans(train, tf), LazyScans(val, tf)


class QueueProgress(Callback):
    """metrics.jsonl for the queue, a step checkpoint every N steps, and save-and-exit(3) on SIGTERM."""

    def __init__(self, run_dir, every_n_steps):
        self.run_dir, self.every = run_dir, every_n_steps
        self.ckpt = os.path.join(run_dir, "last.ckpt")
        self.t0 = time.time()

    def _log(self, rec):
        with open(os.path.join(self.run_dir, "metrics.jsonl"), "a") as f:
            f.write(json.dumps(rec) + "\n")

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        step = trainer.global_step
        if step % 10 == 0:
            loss = float(outputs["loss"]) if isinstance(outputs, dict) else float(outputs)
            rate = 10 / max(time.time() - self.t0, 1e-6)
            self.t0 = time.time()
            self._log({"it": step, "loss": round(loss, 4), "steps_per_s": round(rate, 4)})
            print(f"it {step} loss {loss:.4f} {rate:.3f} steps/s", flush=True)
        if step % self.every == 0:
            trainer.save_checkpoint(self.ckpt)

    def on_validation_end(self, trainer, pl_module):
        if trainer.sanity_checking:
            return
        m = {k: float(v) for k, v in trainer.callback_metrics.items() if k.startswith("val_")}
        self._log({"it": trainer.global_step, **{k: round(v, 4) for k, v in m.items()}})
        print(f"[val] it {trainer.global_step} " + " ".join(f"{k} {v:.4f}" for k, v in m.items()), flush=True)

    def on_train_end(self, trainer, pl_module):
        trainer.save_checkpoint(self.ckpt)

    def on_exception(self, trainer, pl_module, exception):
        if isinstance(exception, SIGTERMException):
            trainer.save_checkpoint(self.ckpt)
            print(f"SIGTERM: saved {self.ckpt} at step {trainer.global_step}", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-dir", required=True)
    p.add_argument("--run-dir", required=True)
    p.add_argument("--variant", choices=sorted(VARIANTS), required=True)
    p.add_argument("--max-hours", type=float, default=48.0, help="cap on training time")
    p.add_argument("--patience", type=int, default=20, help="validations without improvement before stopping")
    p.add_argument("--min-delta", type=float, default=0.002, help="smallest val Dice gain counted as improvement")
    p.add_argument("--val-cases", type=int, default=20)
    p.add_argument("--val-every-steps", type=int, default=500)
    p.add_argument("--ckpt-every-steps", type=int, default=100)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--max-steps", type=int, default=-1, help="optional step cap")
    p.add_argument("--params-json", default=None, help="overrides of the variant's parameters (testing)")
    p.add_argument("--accelerator", default="gpu")
    a = p.parse_args()

    os.makedirs(a.run_dir, exist_ok=True)
    torch.set_float32_matmul_precision("high")  # TF32 (the 2023 runs were fp32; fp16 gave NaNs)
    pl.seed_everything(0)
    params = dict(VARIANTS[a.variant], **json.loads(a.params_json or "{}"))
    with open(os.path.join(a.run_dir, "config.json"), "w") as f:
        json.dump({"variant": a.variant, "train_split": TRAIN_SPLIT[a.variant], "params": params,
                   "max_hours": a.max_hours, "patience": a.patience, "min_delta": a.min_delta}, f, indent=1)
    model = build_model(params)
    n_params = sum(p.numel() for p in model.parameters())
    train_ds, val_ds = datasets(a.data_dir, TRAIN_SPLIT[a.variant], a.val_cases)
    print(f"variant {a.variant}: {n_params / 1e6:.2f}M parameters, {len(train_ds)} train / {len(val_ds)} val scans",
          flush=True)

    dl = dict(batch_size=1, num_workers=a.workers, persistent_workers=a.workers > 0, pin_memory=False)
    progress = QueueProgress(a.run_dir, a.ckpt_every_steps)
    trainer = pl.Trainer(
        accelerator=a.accelerator, devices=1, precision="32-true", max_epochs=-1, max_steps=a.max_steps,
        callbacks=[Timer(duration=dict(seconds=int(a.max_hours * 3600)), interval="step"), progress,
                   EarlyStopping(monitor="val_dice", mode="max", patience=a.patience, min_delta=a.min_delta,
                                 check_on_train_epoch_end=False, verbose=True)],
        logger=TensorBoardLogger(a.run_dir, name="tb", version=""),
        val_check_interval=min(a.val_every_steps, len(train_ds)), check_val_every_n_epoch=None,
        num_sanity_val_steps=0, enable_checkpointing=False, enable_progress_bar=False, log_every_n_steps=10,
    )
    ckpt = progress.ckpt if os.path.exists(progress.ckpt) else None
    if ckpt:
        print(f"resuming from {ckpt}", flush=True)
    try:
        trainer.fit(model, DataLoader(train_ds, shuffle=True, **dl), DataLoader(val_ds, **dl), ckpt_path=ckpt,
                    weights_only=False)  # our own checkpoint (holds the config dataclasses)
    except SIGTERMException:
        sys.exit(3)
    if trainer.received_sigterm:
        sys.exit(3)
    print(f"done: {trainer.global_step} steps", flush=True)


if __name__ == "__main__":
    signal.signal(signal.SIGINT, signal.default_int_handler)
    main()
