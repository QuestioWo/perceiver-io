"""Set up AMOS22 as an nnU-Net v2 dataset for the reference baseline (nnU-Net ResEnc M).

Creates nnUNet_raw/Dataset722_AMOS22 with symlinks to the extracted AMOS files (no copies), and after
nnUNetv2_plan_and_preprocess has run, writes splits_final.json with one fold that reproduces the official split:
train on the 240 `training` scans, validate on the 120 `validation` scans (the split used for every model here).

    python scripts/amos/nnunet_setup.py raw  --amos /mnt/d/datasets/amos22 --nnunet-raw ~/code/nnunet-amos/nnUNet_raw
    python scripts/amos/nnunet_setup.py split --amos /mnt/d/datasets/amos22 --nnunet-preprocessed /mnt/c/datasets/nnunet_preprocessed

CT and MRI share one input channel. The channel is not named "CT", so nnU-Net z-scores every scan individually
(its CT normalisation would apply HU-based clipping to the MRI scans too).
"""

import argparse
import json
import os

DATASET = "Dataset722_AMOS22"


def amos_entries(amos_dir):
    with open(os.path.join(amos_dir, "dataset.json")) as f:
        meta = json.load(f)
    out = {}
    for key in ("training", "validation"):
        for e in meta[key]:
            cid = os.path.basename(e["image"]).split(".")[0]
            out[cid] = (key, os.path.normpath(os.path.join(amos_dir, e["image"])),
                        os.path.normpath(os.path.join(amos_dir, e["label"])))
    return meta, out


def make_raw(amos_dir, raw_root):
    meta, entries = amos_entries(amos_dir)
    root = os.path.join(raw_root, DATASET)
    for sub in ("imagesTr", "labelsTr"):
        os.makedirs(os.path.join(root, sub), exist_ok=True)
    for cid, (_, image, label) in entries.items():
        for src, dst in ((image, os.path.join(root, "imagesTr", f"{cid}_0000.nii.gz")),
                         (label, os.path.join(root, "labelsTr", f"{cid}.nii.gz"))):
            if not os.path.lexists(dst):
                os.symlink(src, dst)
    labels = {v: int(k) for k, v in meta["labels"].items()}
    with open(os.path.join(root, "dataset.json"), "w") as f:
        json.dump({"channel_names": {"0": "CT_or_MRI"}, "labels": labels, "numTraining": len(entries),
                   "file_ending": ".nii.gz", "name": "AMOS22", "description": "AMOS22 training + validation (CT and MRI)"},
                  f, indent=1)
    print(f"{len(entries)} cases linked into {root}")


def make_split(amos_dir, preprocessed_root):
    _, entries = amos_entries(amos_dir)
    split = [{"train": sorted(c for c, (k, _, _) in entries.items() if k == "training"),
              "val": sorted(c for c, (k, _, _) in entries.items() if k == "validation")}]
    path = os.path.join(preprocessed_root, DATASET, "splits_final.json")
    with open(path, "w") as f:
        json.dump(split, f, indent=1)
    print(f"wrote {path}: {len(split[0]['train'])} train / {len(split[0]['val'])} val (fold 0)")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("step", choices=["raw", "split"])
    p.add_argument("--amos", required=True)
    p.add_argument("--nnunet-raw")
    p.add_argument("--nnunet-preprocessed")
    a = p.parse_args()
    if a.step == "raw":
        make_raw(a.amos, os.path.expanduser(a.nnunet_raw))
    else:
        make_split(a.amos, a.nnunet_preprocessed)


if __name__ == "__main__":
    main()
