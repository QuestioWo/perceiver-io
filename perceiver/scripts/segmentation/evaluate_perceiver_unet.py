"""Evaluate a trained Perceiver U-Net on AMOS22 in the original scan geometry.

    python -m perceiver.scripts.segmentation.evaluate_perceiver_unet \
        --run-dir /mnt/d/ml_runs/perceiver-amos/pu_main --data-dir /mnt/c/datasets/amos22_prep_1.5mm \
        --raw-dir /mnt/d/datasets/amos22 [--split val] [--hd95] [--save-predictions DIR]

Predictions are made on the preprocessed grid (sliding window), mapped back to each original scan and compared
with the original label files: per-organ Dice (and HD95 in mm plus normalised surface Dice with --hd95), summarised for CT, MRI and all.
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
from perceiver.model.segmentation.metrics import dice_per_class, surface_metrics
from perceiver.model.segmentation.perceiver_unet import PerceiverUNet, PerceiverUNetConfig
from perceiver.model.segmentation.sliding_window import sliding_window_inference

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


def _nan_list(a):
    return None if a is None else [None if np.isnan(v) else float(v) for v in a]


def _from_list(a):
    return None if a is None else np.array([np.nan if v is None else v for v in a], dtype=float)


def load_cached(path, key):
    """Per-case result saved by an earlier (interrupted) run of the same evaluation, or None."""
    if not os.path.exists(path):
        return None
    with open(path) as f:
        r = json.load(f)
    if r.get("key") != key:
        return None
    return r["case_id"], r["modality"], _from_list(r["dice"]), _from_list(r["hd95"]), _from_list(r["nsd"])


def save_cached(path, key, row):
    cid, modality, dice, hds, nsd = row
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump({"key": key, "case_id": cid, "modality": modality, "dice": _nan_list(dice), "hd95": _nan_list(hds),
                   "nsd": _nan_list(nsd)}, f)
    os.replace(tmp, path)


def score_case(cid, modality, pred_img, label_path, want_surface, save_dir, nsd_tolerance=1.0):
    if save_dir:
        sitk.WriteImage(pred_img, os.path.join(save_dir, f"{cid}.nii.gz"), useCompression=True)
    if label_path is None:
        return cid, modality, None, None, None
    gt_img = sitk.ReadImage(label_path, sitk.sitkUInt8)
    gt = sitk.GetArrayFromImage(gt_img)
    gt[gt >= NUM_CLASSES] = 0
    pred = sitk.GetArrayFromImage(pred_img)
    exclude = ()
    dice = dice_per_class(pred, gt, NUM_CLASSES, exclude)
    hds = nsd = None
    if want_surface:
        spacing_zyx = gt_img.GetSpacing()[::-1]
        sm = np.array([(np.nan, np.nan) if c in exclude else surface_metrics(pred == c, gt == c, spacing_zyx, nsd_tolerance)
                       for c in range(1, NUM_CLASSES)])
        hds, nsd = sm[:, 0], sm[:, 1]
    return cid, modality, dice, hds, nsd


def _score_and_cache(cid, modality, pred_img, label_path, args, cache_path, key):
    row = score_case(cid, modality, pred_img, label_path, args.hd95, args.save_predictions, args.nsd_tolerance)
    if row[2] is not None:
        save_cached(cache_path, key, row)
    return row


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
    p.add_argument("--hd95", action="store_true", help="also compute HD95 and normalised surface Dice (NSD)")
    p.add_argument("--nsd-tolerance", type=float, default=1.0,
                   help="NSD tolerance in mm (AMOS does not document its value; 1 mm as in FLARE21, whose ranking it uses)")
    p.add_argument("--save-predictions", default=None)
    p.add_argument("--out-name", default=None, help="results folder inside the run dir (default eval_<split>)")
    p.add_argument("--predictions-dir", default=None,
                   help="score existing <case_id>.nii.gz label predictions (e.g. nnU-Net) instead of running a model")
    args = p.parse_args()

    if args.predictions_dir:
        ckpt_path, ckpt, model = os.path.abspath(args.predictions_dir), {"iteration": None}, None
        print(f"scoring predictions in {ckpt_path}", flush=True)
    else:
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
    out_dir = os.path.join(args.run_dir, args.out_name or f"eval_{args.split}")
    cache_dir = os.path.join(out_dir, "cases")
    os.makedirs(cache_dir, exist_ok=True)
    # cached per-case results are reused only for the same checkpoint and metric settings (resumable evaluation)
    key = f"{os.path.abspath(ckpt_path)}|{ckpt.get('iteration')}|step={args.step}|surface={args.hd95}|tol={args.nsd_tolerance}"

    pool = ThreadPoolExecutor(max_workers=4)
    futures = []
    t0 = time.time()
    cached_rows = []
    for i, e in enumerate(entries, 1):
        cid, modality = e["case_id"], e["modality"]
        cache_path = os.path.join(cache_dir, f"{cid}.json")
        row = None if args.save_predictions else load_cached(cache_path, key)
        if row is not None:
            cached_rows.append(row)
            continue
        image_path, label_path = paths[cid]
        if model is None:
            pred_img = sitk.ReadImage(os.path.join(args.predictions_dir, f"{cid}.nii.gz"), sitk.sitkUInt8)
            futures.append(pool.submit(lambda cid=cid, modality=modality, pred_img=pred_img, label_path=label_path,
                                       cache_path=cache_path: _score_and_cache(cid, modality, pred_img, label_path,
                                                                               args, cache_path, key)))
            continue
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
        pred_img = probabilities_to_original(probs, meta, reference_image(image_path))
        del probs
        torch.cuda.empty_cache()
        futures.append(pool.submit(lambda cid=cid, modality=modality, pred_img=pred_img, label_path=label_path,
                                   cache_path=cache_path: _score_and_cache(cid, modality, pred_img, label_path, args,
                                                                           cache_path, key)))
        print(f"  {i}/{len(entries)} {cid} ({time.time() - t0:.0f}s)", flush=True)

    if cached_rows:
        print(f"  reused {len(cached_rows)} cached case results", flush=True)
    rows = cached_rows + [f.result() for f in futures]
    pool.shutdown()
    names = [AMOS_LABELS[c] for c in range(1, NUM_CLASSES)]
    scored = [r for r in rows if r[2] is not None]
    if not scored:
        print(f"wrote {len(rows)} predictions to {args.save_predictions}")
        return

    with open(os.path.join(out_dir, "per_case.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["case_id", "modality", "metric"] + names)
        for cid, modality, dice, hds, nsd in scored:
            w.writerow([cid, modality, "dice"] + [f"{v:.4f}" for v in dice])
            if hds is not None:
                w.writerow([cid, modality, "hd95_mm"] + [f"{v:.2f}" for v in hds])
                w.writerow([cid, modality, f"nsd_{args.nsd_tolerance:g}mm"] + [f"{v:.4f}" for v in nsd])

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
            n = np.nanmean(np.array([r[4] for r in sel]), axis=0)
            summary[group]["nsd_tolerance_mm"] = args.nsd_tolerance
            summary[group]["nsd_macro"] = float(np.nanmean(n))
            summary[group]["nsd_per_class"] = dict(zip(names, [round(float(v), 4) for v in n]))
            summary[group]["mean_dsc_nsd"] = (summary[group]["dice_macro"] + summary[group]["nsd_macro"]) / 2
    with open(os.path.join(out_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=1)

    print(f"\n{'organ':22s} " + " ".join(f"{g:>7s}" for g in ("all", "ct", "mri") if g in summary))
    for n in names:
        vals = [summary[g]["dice_per_class"][n] for g in ("all", "ct", "mri") if g in summary]
        print(f"{n:22s} " + " ".join(f"{v:7.4f}" for v in vals))
    print(f"{'macro Dice':22s} " + " ".join(f"{summary[g]['dice_macro']:7.4f}" for g in ("all", "ct", "mri") if g in summary))
    if args.hd95:
        print(f"{'macro HD95 (mm)':22s} " + " ".join(f"{summary[g]['hd95_mm_macro']:7.2f}" for g in ("all", "ct", "mri") if g in summary))
        print(f"{'macro NSD':22s} " + " ".join(f"{summary[g]['nsd_macro']:7.4f}" for g in ("all", "ct", "mri") if g in summary))
        print(f"{'mean(DSC, NSD)':22s} " + " ".join(f"{summary[g]['mean_dsc_nsd']:7.4f}" for g in ("all", "ct", "mri") if g in summary))
    print(f"\nwritten to {out_dir} ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
