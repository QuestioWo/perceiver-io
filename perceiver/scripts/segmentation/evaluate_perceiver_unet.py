"""Evaluate a trained Perceiver U-Net on AMOS22 in the original scan geometry.

    python -m perceiver.scripts.segmentation.evaluate_perceiver_unet \
        --run-dir /mnt/d/ml_runs/perceiver-amos/pu_main --data-dir /mnt/c/datasets/amos22_prep_1.5mm \
        --raw-dir /mnt/d/datasets/amos22 [--split val] [--hd95] [--save-predictions DIR]

Predictions are made on the preprocessed grid (sliding window), mapped back to each original scan and compared
with the original label files: per-organ Dice (and HD95 in mm with --hd95), summarised for CT, MRI and all.
For the unlabelled test split use --split test --save-predictions DIR (no metrics) to produce submission files.
"""

import argparse
import csv
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import SimpleITK as sitk
import torch

from perceiver.data.segmentation.amos import AMOS_LABELS, NUM_CLASSES, load_dataset_index, normalise, probabilities_to_original
from perceiver.model.segmentation.metrics import dice_per_class, hd95
from perceiver.model.segmentation.perceiver_unet import PerceiverUNet, PerceiverUNetConfig
from perceiver.model.segmentation.sliding_window import sliding_window_inference

MRI_UNLABELLED_CLASSES = (14, 15)


def reference_image(path: str) -> sitk.Image:
    """Empty image with the geometry of `path` (reads only the header)."""
    r = sitk.ImageFileReader()
    r.SetFileName(path)
    r.ReadImageInformation()
    ref = sitk.Image(r.GetSize(), sitk.sitkUInt8)
    ref.SetOrigin(r.GetOrigin())
    ref.SetSpacing(r.GetSpacing())
    ref.SetDirection(r.GetDirection())
    return ref


def raw_paths(raw_dir: str):
    with open(os.path.join(raw_dir, "dataset.json")) as f:
        meta = json.load(f)
    out = {}
    for key in ("training", "validation", "test"):
        for e in meta.get(key, []):
            image = e["image"] if isinstance(e, dict) else e
            label = e.get("label") if isinstance(e, dict) else None
            cid = os.path.basename(image).split(".")[0]
            out[cid] = (os.path.normpath(os.path.join(raw_dir, image)),
                        os.path.normpath(os.path.join(raw_dir, label)) if label else None)
    return out


def score_case(cid, modality, pred_img, label_path, want_hd95, save_dir):
    if save_dir:
        sitk.WriteImage(pred_img, os.path.join(save_dir, f"{cid}.nii.gz"), useCompression=True)
    if label_path is None:
        return cid, modality, None, None
    gt_img = sitk.ReadImage(label_path, sitk.sitkUInt8)
    gt = sitk.GetArrayFromImage(gt_img)
    gt[gt >= NUM_CLASSES] = 0
    pred = sitk.GetArrayFromImage(pred_img)
    exclude = MRI_UNLABELLED_CLASSES if modality == "mri" else ()
    dice = dice_per_class(pred, gt, NUM_CLASSES, exclude)
    hds = None
    if want_hd95:
        spacing_zyx = gt_img.GetSpacing()[::-1]
        hds = np.array([np.nan if c in exclude else hd95(pred == c, gt == c, spacing_zyx) for c in range(1, NUM_CLASSES)])
    return cid, modality, dice, hds


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run-dir", required=True)
    p.add_argument("--checkpoint", default=None, help="default: <run-dir>/best.pt")
    p.add_argument("--data-dir", required=True)
    p.add_argument("--raw-dir", required=True)
    p.add_argument("--split", default="val")
    p.add_argument("--modalities", nargs="+", default=["ct", "mri"])
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--step", type=float, default=0.5, help="sliding window step as a fraction of the patch")
    p.add_argument("--hd95", action="store_true")
    p.add_argument("--save-predictions", default=None)
    args = p.parse_args()

    ckpt_path = args.checkpoint or os.path.join(args.run_dir, "best.pt")
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = PerceiverUNetConfig.from_dict(ckpt["model_config"])
    with open(os.path.join(args.run_dir, "config.json")) as f:
        patch = tuple(json.load(f)["args"]["patch_size"])
    model = PerceiverUNet(cfg).cuda().eval()
    model.load_state_dict(ckpt["model"])
    print(f"checkpoint {ckpt_path} (iteration {ckpt.get('iteration')}), patch {patch}", flush=True)

    index = load_dataset_index(args.data_dir)
    entries = [e for e in index["cases"] if e["split"] == args.split and e["modality"] in args.modalities]
    entries = entries[: args.limit] if args.limit else entries
    paths = raw_paths(args.raw_dir)
    if args.save_predictions:
        os.makedirs(args.save_predictions, exist_ok=True)
    out_dir = os.path.join(args.run_dir, f"eval_{args.split}")
    os.makedirs(out_dir, exist_ok=True)

    pool = ThreadPoolExecutor(max_workers=4)
    futures = []
    t0 = time.time()
    for i, e in enumerate(entries, 1):
        cid, modality = e["case_id"], e["modality"]
        with np.load(os.path.join(args.data_dir, "cases", f"{cid}.npz")) as z:
            image = normalise(z["image"], modality, index["ct_normalisation"])
        with open(os.path.join(args.data_dir, "cases", f"{cid}.json")) as f:
            meta = json.load(f)
        x = torch.from_numpy(image)[None, None].cuda().float()

        def predict(b):
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                return model(b)[0]

        logits = sliding_window_inference(predict, x, patch, NUM_CLASSES, step=args.step, batch_size=2,
                                          pad_value=float(image.min()))
        probs = torch.softmax(logits.float(), dim=0).half()
        del logits, x
        image_path, label_path = paths[cid]
        exclude = MRI_UNLABELLED_CLASSES if modality == "mri" else ()
        pred_img = probabilities_to_original(probs, meta, reference_image(image_path), exclude_classes=exclude)
        del probs
        torch.cuda.empty_cache()
        futures.append(pool.submit(score_case, cid, modality, pred_img, label_path, args.hd95, args.save_predictions))
        print(f"  {i}/{len(entries)} {cid} ({time.time() - t0:.0f}s)", flush=True)

    rows = [f.result() for f in futures]
    pool.shutdown()
    names = [AMOS_LABELS[c] for c in range(1, NUM_CLASSES)]
    scored = [r for r in rows if r[2] is not None]
    if not scored:
        print(f"wrote {len(rows)} predictions to {args.save_predictions}")
        return

    with open(os.path.join(out_dir, "per_case.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["case_id", "modality", "metric"] + names)
        for cid, modality, dice, hds in scored:
            w.writerow([cid, modality, "dice"] + [f"{v:.4f}" for v in dice])
            if hds is not None:
                w.writerow([cid, modality, "hd95_mm"] + [f"{v:.2f}" for v in hds])

    summary = {"checkpoint": ckpt_path, "iteration": ckpt.get("iteration"), "split": args.split}
    for group in ("all", "ct", "mri"):
        sel = [r for r in scored if group == "all" or r[1] == group]
        if not sel:
            continue
        d = np.array([r[2] for r in sel])
        per_class = np.nanmean(d, axis=0)
        summary[group] = {"num_cases": len(sel), "dice_macro": float(np.nanmean(per_class)),
                          "dice_per_class": dict(zip(names, [round(float(v), 4) for v in per_class]))}
        if args.hd95:
            h = np.array([r[3] for r in sel])
            hpc = np.nanmean(h, axis=0)
            summary[group]["hd95_mm_macro"] = float(np.nanmean(hpc))
            summary[group]["hd95_mm_per_class"] = dict(zip(names, [round(float(v), 2) for v in hpc]))
    with open(os.path.join(out_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=1)

    print(f"\n{'organ':22s} " + " ".join(f"{g:>7s}" for g in ("all", "ct", "mri") if g in summary))
    for n in names:
        vals = [summary[g]["dice_per_class"][n] for g in ("all", "ct", "mri") if g in summary]
        print(f"{n:22s} " + " ".join(f"{v:7.4f}" for v in vals))
    print(f"{'macro Dice':22s} " + " ".join(f"{summary[g]['dice_macro']:7.4f}" for g in ("all", "ct", "mri") if g in summary))
    if args.hd95:
        print(f"{'macro HD95 (mm)':22s} " + " ".join(f"{summary[g]['hd95_mm_macro']:7.2f}" for g in ("all", "ct", "mri") if g in summary))
    print(f"\nwritten to {out_dir} ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
