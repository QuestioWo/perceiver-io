"""Check that every split used by the AMOS jobs is the official AMOS22 one.

    python scripts/amos/check_splits.py [--raw /mnt/d/datasets/amos22] [--prep /mnt/c/datasets/amos22_prep_1.5mm]

Official (readme.md, dataset.json): training 240 (200 CT + 40 MRI), validation 120 (100 CT + 20 MRI) "for model
selection", test 240 unlabelled; 500 CT and 100 MRI scans in all. The readme says ids below 500 are CT, but case 500
(a test case) is CT (HU values, 512 x 512 slices): ids <= 500 are CT, which also gives the official 500 / 100.
Exits 1 if anything differs.
"""

import argparse
import glob
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))

from perceiver.data.segmentation.amos import modality_of  # noqa: E402

OFFICIAL_COUNTS = {"training": (200, 40), "validation": (100, 20), "test": (200, 40)}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--raw", default="/mnt/d/datasets/amos22")
    p.add_argument("--prep", default="/mnt/c/datasets/amos22_prep_1.5mm")
    p.add_argument("--nnunet-preprocessed", default="/mnt/c/datasets/nnunet_preprocessed/Dataset722_AMOS22")
    p.add_argument("--slab", default="/mnt/d/datasets/amos22_slab2023")
    a = p.parse_args()
    problems = []

    def check(ok, msg):
        print(("ok    " if ok else "WRONG ") + msg)
        if not ok:
            problems.append(msg)

    with open(os.path.join(a.raw, "dataset.json")) as f:
        off = json.load(f)
    ids = {k: {os.path.basename(e["image"] if isinstance(e, dict) else e).split(".")[0] for e in off[k]}
           for k in OFFICIAL_COUNTS}
    for k, (n_ct, n_mri) in OFFICIAL_COUNTS.items():
        ct = sum(modality_of(c) == "ct" for c in ids[k])
        check((ct, len(ids[k]) - ct) == (n_ct, n_mri), f"official {k}: {ct} CT + {len(ids[k]) - ct} MRI")
        folder = {"training": "imagesTr", "validation": "imagesVa", "test": "imagesTs"}[k]
        on_disk = {os.path.basename(f).split(".")[0] for f in glob.glob(os.path.join(a.raw, folder, "*.nii.gz"))}
        check(on_disk == ids[k], f"{folder}: {len(on_disk)} files, as listed")
    tr, va, ts = ids["training"], ids["validation"], ids["test"]
    check(not (tr & va or tr & ts or va & ts), "no case in two official splits")

    if os.path.exists(os.path.join(a.prep, "dataset.json")):
        with open(os.path.join(a.prep, "dataset.json")) as f:
            idx = json.load(f)
        ours = {}
        for e in idx["cases"]:
            ours.setdefault(e["split"], set()).add(e["case_id"])
            if e["modality"] != modality_of(e["case_id"]):
                problems.append(f"{e['case_id']}: modality {e['modality']}")
        for s, k in (("train", "training"), ("val", "validation"), ("test", "test")):
            if s in ours or s != "test":
                check(ours.get(s) == ids[k], f"preprocessed {s}: {len(ours.get(s, ()))} cases = official {k}")
        check(idx["ct_normalisation"] is not None, "CT normalisation computed (from training cases only)")

    split_file = os.path.join(a.nnunet_preprocessed, "splits_final.json")
    if os.path.exists(split_file):
        with open(split_file) as f:
            folds = json.load(f)
        check(set(folds[0]["train"]) == tr and set(folds[0]["val"]) == va,
              "nnU-Net fold 0 = official training / validation")
    else:
        print(f"skip  nnU-Net split (written when its job starts): {split_file}")

    slab_json = os.path.join(a.slab, "dataset.json")
    if os.path.exists(slab_json):
        with open(slab_json) as f:
            slab = json.load(f)
        names = lambda lst: {os.path.basename(e["image"]).split(".")[0] for e in lst}  # noqa: E731
        check(names(slab["training"]) == tr and names(slab["validation"]) == va,
              "2023 slab data: official training / validation lists")

    print("all splits match the official AMOS22 definition" if not problems else f"{len(problems)} problem(s)")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
