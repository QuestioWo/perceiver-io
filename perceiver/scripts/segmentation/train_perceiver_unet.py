"""Train the Perceiver U-Net on preprocessed AMOS22 (see preprocess_amos.py).

    python -m perceiver.scripts.segmentation.train_perceiver_unet \
        --data-dir /mnt/c/datasets/amos22_prep_1.5mm --run-dir /mnt/d/ml_runs/perceiver-amos/pu_main

Re-running the same command resumes from <run-dir>/last.pt. SIGINT/SIGTERM save a checkpoint before exiting.
Ablation without the Perceiver: add --no-perceiver.
"""

import argparse
import json
import math
import os
import signal
import sys
import time
from dataclasses import asdict

import numpy as np
import torch

from perceiver.data.segmentation.amos import AMOS_LABELS, NUM_CLASSES, RandomPatchDataset, load_cases
from perceiver.data.segmentation.gpu_augment import AugmentConfig, augment_batch
from perceiver.model.segmentation.losses import DeepSupervisionLoss, DiceCELoss
from perceiver.model.segmentation.perceiver_unet import PerceiverUNet, PerceiverUNetConfig
from perceiver.model.segmentation.sliding_window import sliding_window_inference

def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-dir", required=True)
    p.add_argument("--run-dir", required=True)
    p.add_argument("--modalities", nargs="+", default=["ct", "mri"])
    p.add_argument("--patch-size", type=int, nargs=3, default=(128, 128, 128), help="z y x voxels")
    p.add_argument("--crop-factor", type=float, default=1.4, help="CPU crop size relative to patch (room for rotation)")
    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument("--iterations", type=int, default=100_000)
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--weight-decay", type=float, default=0.05)
    p.add_argument("--warmup", type=int, default=2000)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--oversample-fg", type=float, default=0.33)
    p.add_argument("--val-every", type=int, default=4000)
    p.add_argument("--val-cases", type=int, default=20)
    p.add_argument("--ckpt-every", type=int, default=2000)
    p.add_argument("--log-every", type=int, default=50)
    p.add_argument("--num-workers", type=int, default=6)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--no-compile", action="store_true")
    p.add_argument("--train-limit", type=int, default=None, help="use only N training cases (testing)")
    p.add_argument("--max-minutes", type=float, default=None, help="stop (with checkpoint) after this long")
    p.add_argument("--no-perceiver", action="store_true", help="ablation: plain residual U-Net")
    p.add_argument("--model-json", default=None, help="JSON dict overriding PerceiverUNetConfig fields")
    p.add_argument("--mirror-p", type=float, nargs=3, default=(0.0, 0.0, 0.0), metavar=("Z", "Y", "X"),
                   help="mirroring probability per axis; x is left-right and swaps left/right organ labels")
    p.add_argument("--aug-json", default=None, help="JSON dict overriding AugmentConfig fields")
    p.add_argument("--pin-memory", action="store_true", help="pinned host memory for batches (off: see docs)")
    return p.parse_args(argv)


def build_config(args) -> PerceiverUNetConfig:
    overrides = json.loads(args.model_json) if args.model_json else {}
    if args.no_perceiver:
        overrides["use_perceiver"] = False
    cfg = PerceiverUNetConfig.from_dict({**asdict(PerceiverUNetConfig(num_classes=NUM_CLASSES)), **overrides})
    return cfg


def lr_lambda(warmup, total):
    def f(it):
        if it < warmup:
            return 0.01 + 0.99 * it / warmup
        return max(0.0, 1.0 - (it - warmup) / max(1, total - warmup)) ** 0.9

    return f


def save_atomic(obj, path):
    tmp = path + ".tmp"
    torch.save(obj, tmp)
    os.replace(tmp, path)


@torch.no_grad()
def validate(model, cases, patch_size, device):
    model.eval()
    scores = []  # (n_cases, NUM_CLASSES - 1)
    t = time.time()
    for case in cases:
        image = torch.from_numpy(case.image)[None, None].to(device).float()

        def predict(x):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                return model(x)[0]

        logits = sliding_window_inference(predict, image, patch_size, NUM_CLASSES, step=0.5, batch_size=2,
                                          pad_value=case.pad_value)
        pred = logits.argmax(0)
        target = torch.from_numpy(case.label).to(device).long()
        row = np.full(NUM_CLASSES - 1, np.nan)
        for c in range(1, NUM_CLASSES):
            p, g = pred == c, target == c
            ps, gs = p.sum().item(), g.sum().item()
            if ps + gs > 0:
                row[c - 1] = 2.0 * (p & g).sum().item() / (ps + gs)
        scores.append(row)
        del image, logits, pred, target
    model.train()
    scores = np.array(scores)
    per_class = np.nanmean(scores, axis=0)
    mods = np.array([c.modality for c in cases])
    out = {
        "val_dice": float(np.nanmean(per_class)),
        "val_dice_per_class": [None if np.isnan(v) else float(v) for v in per_class],
        "val_seconds": time.time() - t,
    }
    for m in ("ct", "mri"):
        if (mods == m).any():
            out[f"val_dice_{m}"] = float(np.nanmean(np.nanmean(scores[mods == m], axis=0)))
    return out


def main(argv=None):
    args = parse_args(argv)
    os.makedirs(args.run_dir, exist_ok=True)
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    device = torch.device("cuda")

    ckpt_path = os.path.join(args.run_dir, "last.pt")
    resume = torch.load(ckpt_path, map_location="cpu", weights_only=False) if os.path.exists(ckpt_path) else None
    cfg = PerceiverUNetConfig.from_dict(resume["model_config"]) if resume else build_config(args)
    with open(os.path.join(args.run_dir, "config.json"), "w") as f:
        json.dump({"model": cfg.to_dict(), "args": vars(args)}, f, indent=1)

    torch.manual_seed(args.seed)
    model = PerceiverUNet(cfg).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    optimizer = torch.optim.AdamW(model.parameter_groups(args.weight_decay), lr=args.lr, betas=(0.9, 0.999), eps=1e-6)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda(args.warmup, args.iterations))
    start_it, best = 0, -1.0
    if resume:
        model.load_state_dict(resume["model"])
        optimizer.load_state_dict(resume["optimizer"])
        scheduler.load_state_dict(resume["scheduler"])
        start_it, best = resume["iteration"], resume["best_val_dice"]
        print(f"resumed from iteration {start_it} (best val dice {best:.4f})", flush=True)
    print(f"model: {n_params / 1e6:.1f}M parameters, perceiver={cfg.use_perceiver}", flush=True)
    if start_it >= args.iterations:
        print("already finished")
        return

    t0 = time.time()
    train_cases = load_cases(args.data_dir, "train", args.modalities, limit=args.train_limit)
    val_cases = load_cases(args.data_dir, "val", args.modalities, limit=args.val_cases)
    gib = sum(c.image.nbytes + c.label.nbytes for c in train_cases + val_cases) / 2**30
    print(f"loaded {len(train_cases)} train / {len(val_cases)} val cases ({gib:.1f} GiB) in {time.time() - t0:.0f}s",
          flush=True)

    patch = tuple(args.patch_size)
    crop = tuple(int(math.ceil(p * args.crop_factor / 2) * 2) for p in patch)
    dataset = RandomPatchDataset(train_cases, crop, (args.iterations - start_it) * args.batch_size,
                                 args.oversample_fg, seed=args.seed, start=start_it * args.batch_size)
    loader = torch.utils.data.DataLoader(
        dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=args.pin_memory,
        drop_last=True, persistent_workers=args.num_workers > 0, prefetch_factor=4 if args.num_workers > 0 else None,
    )
    aug_overrides = json.loads(args.aug_json) if args.aug_json else {}
    aug_overrides.setdefault("p_mirror", tuple(args.mirror_p))
    aug_cfg = AugmentConfig(**aug_overrides)
    print(f"augmentation: {aug_cfg}", flush=True)
    loss_fn = DeepSupervisionLoss(DiceCELoss())
    train_fwd = model if args.no_compile else torch.compile(model)

    from torch.utils.tensorboard import SummaryWriter

    writer = SummaryWriter(os.path.join(args.run_dir, "tb"))
    log_f = open(os.path.join(args.run_dir, "metrics.jsonl"), "a")

    def log(rec):
        log_f.write(json.dumps(rec) + "\n")
        log_f.flush()
        for k, v in rec.items():
            if isinstance(v, (int, float)) and k != "it":
                writer.add_scalar(k, v, rec["it"])

    stop = {"flag": False}

    def on_signal(signum, frame):
        print(f"signal {signum}: stopping after this iteration", flush=True)
        stop["flag"] = True

    signal.signal(signal.SIGTERM, on_signal)
    signal.signal(signal.SIGINT, on_signal)

    def checkpoint(it):
        save_atomic(
            {"model": model.state_dict(), "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
             "iteration": it, "best_val_dice": best, "model_config": cfg.to_dict(), "args": vars(args)},
            ckpt_path,
        )

    model.train()
    it = start_it
    t_start = time.time()
    t_log, data_wait, losses, skipped = time.time(), 0.0, [], 0
    grad_norm = torch.tensor(0.0)
    t_data = time.time()
    for image, label in loader:
        image = image.to(device, non_blocking=True)
        label = label.to(device, non_blocking=True)
        data_wait += time.time() - t_data
        image, label = augment_batch(image, label, patch, aug_cfg)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            outputs = train_fwd(image)
        loss = loss_fn(outputs, label)
        optimizer.zero_grad(set_to_none=True)
        if not torch.isfinite(loss):
            skipped += 1
            if skipped > 20:
                raise RuntimeError("too many non-finite losses")
        else:
            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            optimizer.step()
            losses.append(loss.item())
        scheduler.step()
        it += 1

        if it % args.log_every == 0:
            dt = time.time() - t_log
            rec = {"it": it, "loss": float(np.mean(losses)) if losses else float("nan"),
                   "lr": scheduler.get_last_lr()[0], "grad_norm": float(grad_norm), "it_per_s": args.log_every / dt,
                   "data_wait_frac": data_wait / dt, "gpu_mem_gib": torch.cuda.max_memory_allocated() / 2**30,
                   "skipped": skipped}
            log(rec)
            eta_h = (args.iterations - it) / rec["it_per_s"] / 3600
            print(f"it {it} loss {rec['loss']:.4f} lr {rec['lr']:.2e} {rec['it_per_s']:.2f} it/s "
                  f"data-wait {rec['data_wait_frac']:.0%} mem {rec['gpu_mem_gib']:.1f}G eta {eta_h:.1f}h", flush=True)
            t_log, data_wait, losses = time.time(), 0.0, []

        if it % args.val_every == 0 or it == args.iterations:
            v = validate(model, val_cases, patch, device)
            v["it"] = it
            log({k: val for k, val in v.items() if not isinstance(val, list)})
            log_f.write(json.dumps({"it": it, "val_dice_per_class": v["val_dice_per_class"]}) + "\n")
            for c, d in enumerate(v["val_dice_per_class"], start=1):
                if d is not None:
                    writer.add_scalar(f"val_dice_class/{c:02d}_{AMOS_LABELS[c].replace(' ', '_')}", d, it)
            print(f"[val] it {it} dice {v['val_dice']:.4f} "
                  + " ".join(f"{m} {v[f'val_dice_{m}']:.4f}" for m in ("ct", "mri") if f"val_dice_{m}" in v)
                  + f" ({v['val_seconds']:.0f}s)", flush=True)
            if v["val_dice"] > best:
                best = v["val_dice"]
                save_atomic({"model": model.state_dict(), "model_config": cfg.to_dict(), "iteration": it,
                             "val": v}, os.path.join(args.run_dir, "best.pt"))
            t_log = time.time()

        out_of_time = args.max_minutes is not None and (time.time() - t_start) / 60 > args.max_minutes
        if it % args.ckpt_every == 0 or it == args.iterations or stop["flag"] or out_of_time:
            checkpoint(it)
        if stop["flag"] or out_of_time:
            print(f"stopped at iteration {it}; rerun the same command to resume", flush=True)
            break
        t_data = time.time()

    writer.close()
    log_f.close()
    if it < args.iterations:
        print(f"not finished: iteration {it} of {args.iterations}", flush=True)
        sys.exit(3)  # lets a queue tell an interrupted run from a finished one
    print(f"done: iteration {it}, best val dice {best:.4f}", flush=True)


if __name__ == "__main__":
    main()
