"""Preprocess AMOS22 for patch-based training.

    python -m perceiver.scripts.segmentation.preprocess_amos \
        --raw-dir /mnt/d/datasets/amos22 --out-dir /mnt/c/datasets/amos22_prep_1.5mm --spacing 1.5 1.5 1.5

Uses the official `dataset.json` splits ("training" -> train, "validation" -> val, "test" -> test if requested).
Resumable: cases whose output already exists are skipped.
"""

import argparse
import json
import multiprocessing as mp
import os
import time

import numpy as np

from perceiver.data.segmentation.amos import AMOS_LABELS, case_id, modality_of, preprocess_case, save_case


def _entries(raw_dir, meta, key, split):
    out = []
    for e in meta.get(key, []):
        image = e["image"] if isinstance(e, dict) else e
        label = e.get("label") if isinstance(e, dict) else None
        image = os.path.normpath(os.path.join(raw_dir, image))
        label = os.path.normpath(os.path.join(raw_dir, label)) if label else None
        out.append((case_id(image), image, label, split))
    return out


def _work(job):
    cid, image, label, split, out_dir, spacing = job
    import SimpleITK as sitk

    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(2)
    t = time.time()
    case = preprocess_case(image, label, spacing)
    case["meta"]["split"] = split
    save_case(os.path.join(out_dir, "cases"), case)
    if case["ct_fg_sample"] is not None:
        np.save(os.path.join(out_dir, "cases", f"{cid}_ctfg.npy"), case["ct_fg_sample"])
    return cid, time.time() - t


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--raw-dir", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--spacing", type=float, nargs=3, default=(1.5, 1.5, 1.5), help="x y z in mm")
    p.add_argument("--splits", nargs="+", default=["training", "validation"], choices=["training", "validation", "test"])
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--limit", type=int, default=None, help="only the first N cases of each split (testing)")
    args = p.parse_args()

    with open(os.path.join(args.raw_dir, "dataset.json")) as f:
        raw_meta = json.load(f)
    split_names = {"training": "train", "validation": "val", "test": "test"}
    jobs = []
    for key in args.splits:
        entries = _entries(args.raw_dir, raw_meta, key, split_names[key])
        jobs += entries[: args.limit] if args.limit else entries
    os.makedirs(os.path.join(args.out_dir, "cases"), exist_ok=True)

    todo = [j for j in jobs if not os.path.exists(os.path.join(args.out_dir, "cases", f"{j[0]}.json"))]
    print(f"{len(jobs)} cases, {len(todo)} to preprocess with {args.workers} workers", flush=True)
    t0 = time.time()
    with mp.get_context("spawn").Pool(args.workers, maxtasksperchild=20) as pool:
        for i, (cid, dt) in enumerate(
            pool.imap_unordered(_work, [j + (args.out_dir, tuple(args.spacing)) for j in todo]), 1
        ):
            if i % 10 == 0 or i == len(todo):
                print(f"  {i}/{len(todo)} done ({cid} {dt:.1f}s, elapsed {time.time() - t0:.0f}s)", flush=True)

    cases, ct_samples = [], []
    for cid, _, _, split in jobs:
        with open(os.path.join(args.out_dir, "cases", f"{cid}.json")) as f:
            meta = json.load(f)
        cases.append(
            {
                "case_id": cid,
                "split": split,
                "modality": modality_of(cid),
                "prep_size_xyz": meta["prep_size"],
                "classes_present": meta.get("classes_present"),
            }
        )
        ctfg = os.path.join(args.out_dir, "cases", f"{cid}_ctfg.npy")
        if split == "train" and os.path.exists(ctfg):
            ct_samples.append(np.load(ctfg))

    norm = None
    if ct_samples:
        v = np.concatenate(ct_samples)
        lo, hi = np.percentile(v, [0.5, 99.5])
        vc = np.clip(v, lo, hi)
        norm = {"clip_low": float(lo), "clip_high": float(hi), "mean": float(vc.mean()), "std": float(vc.std()),
                "num_samples": int(len(v))}
    index = {
        "source": os.path.abspath(args.raw_dir),
        "labels": {str(k): v for k, v in AMOS_LABELS.items()},
        "target_spacing_xyz": list(args.spacing),
        "ct_normalisation": norm,
        "cases": cases,
    }
    tmp = os.path.join(args.out_dir, "dataset.json.tmp")  # atomic: running jobs may read the index
    with open(tmp, "w") as f:
        json.dump(index, f, indent=1)
    os.replace(tmp, os.path.join(args.out_dir, "dataset.json"))
    by = {}
    for c in cases:
        by[(c["split"], c["modality"])] = by.get((c["split"], c["modality"]), 0) + 1
    print("cases:", {f"{s}/{m}": n for (s, m), n in sorted(by.items())})
    print("CT normalisation:", norm)


if __name__ == "__main__":
    main()
