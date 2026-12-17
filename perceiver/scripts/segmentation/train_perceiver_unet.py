"""Train the Perceiver U-Net on preprocessed AMOS22 (see preprocess_amos.py).

    python -m perceiver.scripts.segmentation.train_perceiver_unet \
        --data-dir /mnt/c/datasets/amos22_prep_1.5mm --run-dir /mnt/d/ml_runs/perceiver-amos/pu_main

Re-running the same command resumes from <run-dir>/last.pt. SIGINT/SIGTERM save a checkpoint before exiting.
Ablation without the Perceiver: add --no-perceiver.

Training to convergence (--extend-iterations N): after the main schedule (--iterations, warm-up + poly decay),
the model is validated on the whole validation split and training continues in extension cycles of N
iterations (warm restart to --extend-lr-factor x the peak LR, then poly decay again). Extensions continue while
a cycle raises the full-validation Dice by at least --extend-min-gain, up to --max-total-iterations. The model at
the end of every cycle is kept as cycle_<iteration>.pt.
"""

import argparse
import json
import math
import os
import queue
import signal
import sys
import threading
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
    p.add_argument("--loss-json", default=None, help="JSON dict of DiceCELoss arguments (ce_weight, dice_weight)")
    p.add_argument("--holdout", type=int, default=0,
                   help="hold N training cases out of training and validate on them instead of the val split "
                        "(hyperparameter search: keeps the val split untouched)")
    p.add_argument("--extend-iterations", type=int, default=0, help="length of each extension cycle (0: none)")
    p.add_argument("--extend-lr-factor", type=float, default=0.5, help="peak LR of extension cycles, x --lr")
    p.add_argument("--extend-warmup", type=int, default=1000)
    p.add_argument("--extend-min-gain", type=float, default=0.002,
                   help="full-validation Dice gain a cycle must bring for another to follow")
    p.add_argument("--extend-val-cases", type=int, default=0, help="cases for the full validation (0: all)")
    p.add_argument("--max-total-iterations", type=int, default=400_000)
    p.add_argument("--train-splits", nargs="+", default=["train"], choices=["train", "val"],
                   help="official splits to train on; train val = all 360 labelled scans (final models: the val "
                        "split is then training data and its validation Dice only a fit check)")
    p.add_argument("--cycles-from", default=None,
                   help="finished run dir whose schedule (main + extension cycles) to repeat, with no extension "
                        "decisions (final models trained on train + val, which has no validation split left)")
    p.add_argument("--hparams-json", default=None,
                   help="JSON file of argument values (argparse names, e.g. lr, aug_json) overriding the command line")
    args = p.parse_args(argv)
    if args.hparams_json:
        with open(args.hparams_json) as f:
            for k, v in json.load(f).items():
                if not hasattr(args, k):
                    raise SystemExit(f"--hparams-json: unknown argument {k}")
                setattr(args, k, v)
    return args


def build_config(args) -> PerceiverUNetConfig:
    overrides = json.loads(args.model_json) if args.model_json else {}
    if args.no_perceiver:
        overrides["use_perceiver"] = False
    cfg = PerceiverUNetConfig.from_dict({**asdict(PerceiverUNetConfig(num_classes=NUM_CLASSES)), **overrides})
    return cfg


def lr_factor(cycles):
    """LR multiplier per iteration. Each cycle {start, end, warmup, peak}: linear warm-up to `peak`, then poly
    decay to 0 at `end`. `cycles` may grow while training (the function reads the list it was given)."""

    def f(it):
        c = next((c for c in cycles if it < c["end"]), cycles[-1])
        t = it - c["start"]
        if t < c["warmup"]:
            return c["peak"] * (0.01 + 0.99 * t / c["warmup"])
        return c["peak"] * max(0.0, 1.0 - (t - c["warmup"]) / max(1, c["end"] - c["start"] - c["warmup"])) ** 0.9

    return f


def lr_lambda(warmup, total):
    return lr_factor([dict(start=0, end=total, warmup=warmup, peak=1.0)])


def save_atomic(obj, path):
    tmp = path + ".tmp"
    torch.save(obj, tmp)
    os.replace(tmp, path)


@torch.no_grad()
class CudaPrefetcher:
    """Iterate a DataLoader with its batches already on the GPU.

    A background thread copies each batch on a side CUDA stream, `depth` batches ahead. Copies from pageable
    memory synchronise the stream they run on; on the side stream that no longer stalls the training stream, so
    the GPU keeps working while the next batch is fetched and copied.
    """

    def __init__(self, loader, device, depth=3):
        self.device, self.q, self.done = device, queue.Queue(maxsize=depth), threading.Event()
        self.stream = torch.cuda.Stream(device)
        self.thread = threading.Thread(target=self._run, args=(loader,), daemon=True)
        self.thread.start()

    def _put(self, item):
        while not self.done.is_set():
            try:
                self.q.put(item, timeout=0.5)
                return True
            except queue.Full:
                pass
        return False

    def _run(self, loader):
        try:
            with torch.cuda.stream(self.stream):
                for image, label in loader:
                    image = image.to(self.device, non_blocking=True)
                    label = label.to(self.device, non_blocking=True)
                    event = torch.cuda.Event()
                    event.record(self.stream)
                    if not self._put((image, label, event)):
                        return
        except Exception as e:  # handed to the training thread
            self._put(e)
            return
        self._put(None)

    def __iter__(self):
        stream = torch.cuda.current_stream(self.device)
        while True:
            item = self.q.get()
            if item is None:
                return
            if isinstance(item, Exception):
                raise item
            image, label, event = item
            stream.wait_event(event)
            image.record_stream(stream)
            label.record_stream(stream)
            yield image, label

    def close(self):
        self.done.set()
        while self.thread.is_alive():
            try:
                self.q.get(timeout=0.1)
            except queue.Empty:
                pass
        self.thread.join()


def reference_cycles(run_dir):
    """The training schedule of a finished run (its checkpoint's cycles)."""
    if not os.path.exists(os.path.join(run_dir, "TRAINED")):
        raise SystemExit(f"--cycles-from {run_dir}: that run has not finished training")
    ckpt = torch.load(os.path.join(run_dir, "last.pt"), map_location="cpu", weights_only=False)
    cycles = ckpt.get("cycles") or [dict(start=0, end=ckpt["iteration"], warmup=ckpt["args"]["warmup"], peak=1.0)]
    if cycles[-1]["end"] != ckpt["iteration"]:
        raise SystemExit(f"--cycles-from {run_dir}: checkpoint at {ckpt['iteration']}, schedule ends at "
                         f"{cycles[-1]['end']}")
    return cycles


def holdout_split(cases, n):
    """n cases spread evenly over the (id-sorted) list, so CT and MRI are held out in proportion."""
    idx = set(np.linspace(0, len(cases) - 1, n).round().astype(int).tolist()) if n else set()
    return [c for i, c in enumerate(cases) if i not in idx], [c for i, c in enumerate(cases) if i in idx]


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
    # fused: a step whose loss or gradient is not finite is skipped on the GPU (found_inf), with no host sync
    optimizer = torch.optim.AdamW(model.parameter_groups(args.weight_decay), lr=args.lr, betas=(0.9, 0.999), eps=1e-6,
                                  fused=True)
    # the main schedule, then any extension cycles (kept in the checkpoint)
    if resume:
        cycles = resume.get("cycles") or [dict(start=0, end=args.iterations, warmup=args.warmup, peak=1.0)]
    elif args.cycles_from:
        cycles = reference_cycles(args.cycles_from)
        print(f"schedule from {args.cycles_from}: " + ", ".join(f"{c['start']}-{c['end']} (x{c['peak']})" for c in cycles),
              flush=True)
    else:
        cycles = [dict(start=0, end=args.iterations, warmup=args.warmup, peak=1.0)]
    if args.cycles_from:
        args.extend_iterations = 0  # the schedule is fixed
    cycle_scores = (resume or {}).get("cycle_scores", [])
    schedule = lr_factor(cycles)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, schedule)
    start_it, best = 0, -1.0
    if resume:
        model.load_state_dict(resume["model"])
        optimizer.load_state_dict(resume["optimizer"])
        for g in optimizer.param_groups:  # load_state_dict restores the saved flags (foreach, in older checkpoints)
            g["fused"], g["foreach"] = True, None
        for st in optimizer.state.values():  # the fused step keeps its step counters on the GPU
            if "step" in st:
                st["step"] = st["step"].to(device=device, dtype=torch.float32)
        scheduler.load_state_dict(resume["scheduler"])
        start_it, best = resume["iteration"], resume["best_val_dice"]
        print(f"resumed from iteration {start_it} (best val dice {best:.4f})", flush=True)
    print(f"model: {n_params / 1e6:.1f}M parameters, perceiver={cfg.use_perceiver}", flush=True)

    from torch.utils.tensorboard import SummaryWriter

    writer = SummaryWriter(os.path.join(args.run_dir, "tb"))
    log_f = open(os.path.join(args.run_dir, "metrics.jsonl"), "a")

    def log(rec):
        log_f.write(json.dumps(rec) + "\n")
        log_f.flush()
        for k, v in rec.items():
            if isinstance(v, (int, float)) and not isinstance(v, bool) and k != "it":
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
             "iteration": it, "best_val_dice": best, "model_config": cfg.to_dict(), "args": vars(args),
             "cycles": cycles, "cycle_scores": cycle_scores},
            ckpt_path,
        )

    data = {}

    def load_data():
        t0 = time.time()
        train = [c for split in args.train_splits
                 for c in load_cases(args.data_dir, split, args.modalities, limit=args.train_limit)]
        if "val" in args.train_splits:
            print("training on the val split too: its validation Dice is a fit check, not a held-out score",
                  flush=True)
        if args.holdout:
            train, val = holdout_split(train, args.holdout)
        else:
            val = load_cases(args.data_dir, "val", args.modalities, limit=args.val_cases)
        gib = sum(c.image.nbytes + c.label.nbytes for c in train + val) / 2**30
        print(f"loaded {len(train)} train / {len(val)} {'held-out' if args.holdout else 'val'} cases ({gib:.1f} GiB) "
              f"in {time.time() - t0:.0f}s", flush=True)
        data.update(train=train, val=val)

    patch = tuple(args.patch_size)
    crop = tuple(int(math.ceil(p * args.crop_factor / 2) * 2) for p in patch)
    aug_overrides = json.loads(args.aug_json) if args.aug_json else {}
    aug_overrides.setdefault("p_mirror", tuple(args.mirror_p))
    aug_cfg = AugmentConfig(**aug_overrides)
    print(f"augmentation: {aug_cfg}", flush=True)
    loss_fn = DeepSupervisionLoss(DiceCELoss(**(json.loads(args.loss_json) if args.loss_json else {})))
    train_fwd = model if args.no_compile else torch.compile(model)
    t_start = time.time()
    it = start_it

    def train_until(end):
        """Train up to iteration `end`. False if stopped first (signal or --max-minutes)."""
        nonlocal it, best
        dataset = RandomPatchDataset(data["train"], crop, (end - it) * args.batch_size, args.oversample_fg,
                                     seed=args.seed, start=it * args.batch_size)
        loader = torch.utils.data.DataLoader(
            dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers,
            pin_memory=args.pin_memory, drop_last=True, prefetch_factor=4 if args.num_workers > 0 else None,
        )
        batches = CudaPrefetcher(loader, device)
        batch_iter = iter(batches)
        model.train()
        zero = lambda: torch.zeros((), device=device)  # noqa: E731
        loss_sum, loss_n, n_bad, grad_norm = zero(), zero(), zero(), zero()
        t_log, data_wait = time.time(), 0.0
        try:
            while it < end:
                t_data = time.time()
                image, label = next(batch_iter)
                data_wait += time.time() - t_data
                image, label = augment_batch(image, label, patch, aug_cfg)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    outputs = train_fwd(image)
                loss = loss_fn(outputs, label)
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
                bad = (~torch.isfinite(loss) | ~torch.isfinite(grad_norm)).float()
                optimizer.found_inf = bad  # the fused step leaves the weights and moments untouched when bad == 1
                optimizer.step()
                n_bad += bad
                loss_sum += torch.where(bad > 0, 0.0, loss.detach())
                loss_n += 1.0 - bad
                scheduler.step()
                it += 1

                if it % args.log_every == 0:
                    dt = time.time() - t_log
                    skipped = int(n_bad.item())
                    if skipped > 20:
                        raise RuntimeError("too many non-finite losses")
                    n = loss_n.item()
                    rec = {"it": it, "loss": loss_sum.item() / n if n else float("nan"),
                           "lr": scheduler.get_last_lr()[0], "grad_norm": float(grad_norm),
                           "it_per_s": args.log_every / dt, "data_wait_frac": data_wait / dt,
                           "gpu_mem_gib": torch.cuda.max_memory_allocated() / 2**30, "skipped": skipped}
                    log(rec)
                    eta_h = (end - it) / rec["it_per_s"] / 3600
                    print(f"it {it} loss {rec['loss']:.4f} lr {rec['lr']:.2e} {rec['it_per_s']:.2f} it/s "
                          f"data-wait {rec['data_wait_frac']:.0%} mem {rec['gpu_mem_gib']:.1f}G eta {eta_h:.1f}h",
                          flush=True)
                    t_log, data_wait = time.time(), 0.0
                    loss_sum.zero_()
                    loss_n.zero_()

                if it % args.val_every == 0 or it == end:
                    v = validate(model, data["val"], patch, device)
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
                if it % args.ckpt_every == 0 or it == end or stop["flag"] or out_of_time:
                    checkpoint(it)
                if stop["flag"] or out_of_time:
                    print(f"stopped at iteration {it}; rerun the same command to resume", flush=True)
                    return False
        finally:
            batches.close()
            del batch_iter, batches, loader
        return True

    def full_validation():
        """Validation Dice on the whole val split (or --extend-val-cases), for the extension decision."""
        limit = args.extend_val_cases or None
        cases = data["val"] if args.holdout else load_cases(args.data_dir, "val", args.modalities, limit=limit,
                                                             verbose=False)
        v = validate(model, cases, patch, device)
        out = {"it": it, "full_val_dice": v["val_dice"], "full_val_cases": len(cases)}
        del cases
        for m in ("ct", "mri"):
            if f"val_dice_{m}" in v:
                out[f"full_val_dice_{m}"] = v[f"val_dice_{m}"]
        out["full_val_seconds"] = v["val_seconds"]
        return out

    def next_cycle():
        """The next extension cycle, or None (with the reason) when training is complete."""
        end = cycles[-1]["end"]
        scores = [s["full_val_dice"] for s in cycle_scores]
        if len(scores) >= 2 and scores[-1] - max(scores[:-1]) < args.extend_min_gain:
            return None, f"last cycle gained {scores[-1] - max(scores[:-1]):+.4f} < {args.extend_min_gain}"
        if end + args.extend_iterations > args.max_total_iterations:
            return None, f"--max-total-iterations {args.max_total_iterations} reached"
        cyc = dict(start=end, end=end + args.extend_iterations, warmup=args.extend_warmup, peak=args.extend_lr_factor)
        return cyc, "first extension" if len(scores) < 2 else f"last cycle gained {scores[-1] - max(scores[:-1]):+.4f}"

    while True:
        if it < cycles[-1]["end"]:
            if not data:
                load_data()
            if not train_until(cycles[-1]["end"]):
                writer.close()
                log_f.close()
                sys.exit(3)  # lets a queue tell an interrupted run from a finished one
        if not args.extend_iterations:
            break
        if len(cycle_scores) < len(cycles):
            if not data:
                load_data()
            print(f"cycle {len(cycles)} finished at iteration {it}: full validation", flush=True)
            s = full_validation()
            cycle_scores.append(s)
            log(s)
            print(f"[full val] it {it} dice {s['full_val_dice']:.4f} "
                  + " ".join(f"{m} {s[f'full_val_dice_{m}']:.4f}" for m in ("ct", "mri") if f"full_val_dice_{m}" in s)
                  + f" ({s['full_val_seconds']:.0f}s)", flush=True)
            save_atomic({"model": model.state_dict(), "model_config": cfg.to_dict(), "iteration": it, "full_val": s},
                        os.path.join(args.run_dir, f"cycle_{it}.pt"))
            checkpoint(it)
            if stop["flag"]:
                sys.exit(3)
        cyc, reason = next_cycle()
        log({"it": it, "extend": cyc is not None, "reason": reason})
        if cyc is None:
            print(f"training complete at iteration {it}: {reason}", flush=True)
            break
        cycles.append(cyc)
        for g, base in zip(optimizer.param_groups, scheduler.base_lrs):  # warm restart from here
            g["lr"] = base * schedule(it)
        scheduler._last_lr = [g["lr"] for g in optimizer.param_groups]
        checkpoint(it)
        print(f"extension cycle {len(cycles)}: iterations {cyc['start']}-{cyc['end']}, peak LR x{cyc['peak']} "
              f"({reason})", flush=True)

    writer.close()
    log_f.close()
    print(f"done: iteration {it}, best val dice {best:.4f}", flush=True)


if __name__ == "__main__":
    main()
