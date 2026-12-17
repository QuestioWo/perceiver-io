"""Predict the AMOS22 validation scans with a 2023 slab model and map them back to each scan's original grid.

As the 2023 inference script did: the model labels slices [slabs_start, slabs_start + slabs_depth) of the 220-slice
template (everything else is background) and the label map goes back through the inverse of the scan's affine
co-registration onto its original grid (nearest neighbour). Unlike 2023, the result keeps the original image's
geometry (the 2023 script overwrote its direction with the template's) and empty predictions are left empty.

Then the process becomes evaluate_perceiver_unet.py --predictions-dir, so the scores are computed exactly as for the
other models. Already written predictions are skipped, so an interrupted run resumes.

    python -m perceiver.scripts.segmentation.predict_slab2023 --run-dir RUN --slab-data /mnt/d/datasets/amos22_slab2023 \\
        --data-dir /mnt/c/datasets/amos22_prep_1.5mm --raw-dir /mnt/d/datasets/amos22
"""

import argparse
import os
import sys
import time

import numpy as np
import SimpleITK as sitk
import torch

from perceiver.data.segmentation import miccai
from perceiver.scripts.segmentation.train_slab2023 import SlabMapper


def to_original(pred_zyx, template_img, tx, reference):
    p = sitk.GetImageFromArray(pred_zyx.astype(np.uint8))
    p.CopyInformation(template_img)
    return sitk.Resample(p, reference, tx.GetInverse(), sitk.sitkNearestNeighbor, 0, sitk.sitkUInt8)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run-dir", required=True)
    p.add_argument("--checkpoint", default=None, help="default: <run-dir>/last.ckpt")
    p.add_argument("--slab-data", required=True, help="output of scripts/amos/slab2023_preprocess.py")
    p.add_argument("--data-dir", required=True, help="passed on to the evaluator")
    p.add_argument("--raw-dir", required=True, help="AMOS22 with imagesVa/labelsVa")
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--no-eval", action="store_true")
    p.add_argument("--device", default="cuda")
    a = p.parse_args()

    out_dir = os.path.join(a.run_dir, "predictions_val")
    os.makedirs(out_dir, exist_ok=True)
    torch.set_float32_matmul_precision("high")
    model = SlabMapper.load_from_checkpoint(a.checkpoint or os.path.join(a.run_dir, "last.ckpt"), map_location="cpu",
                                       weights_only=False)
    model = model.eval().to(a.device)
    lo, depth = model.slabs_start, model.slabs_depth

    loader = miccai.MICCAILoader(a.slab_data, False, 0)
    tf_image, _ = miccai.miccai_transform(True, random_crop=None, normalize=True)
    names = [os.path.basename(e["image"]) for e in loader.metadata["validation"]][: a.limit]
    by_name = {os.path.basename(e["image"]): fn for e, fn in zip(loader.metadata["validation"], loader.data["val"])}
    t0 = time.time()
    for i, name in enumerate(names, 1):
        dst = os.path.join(out_dir, name)
        if os.path.exists(dst):
            continue
        item = by_name[name]()
        x = tf_image(item["image"]).unsqueeze(0).to(a.device)  # (1, y, x, z)
        with torch.no_grad():
            logits, _ = model({"image": x, "label": None})
        pred = logits.argmax(1)[0].cpu().numpy()  # (y, x, depth)
        full = np.zeros(miccai.IMAGE_SIZE, dtype=np.uint8)  # (z, y, x)
        full[lo:lo + depth] = np.einsum("w h d -> d w h", pred)
        template_img = sitk.ReadImage(os.path.join(a.slab_data, miccai.MICCAILoader.IMAGES_VA_PREPROCESSED, name))
        r = sitk.ImageFileReader()
        r.SetFileName(os.path.join(a.raw_dir, "imagesVa", name))
        r.ReadImageInformation()
        reference = sitk.Image(r.GetSize(), sitk.sitkUInt8)
        reference.SetSpacing(r.GetSpacing())
        reference.SetOrigin(r.GetOrigin())
        reference.SetDirection(r.GetDirection())
        out = to_original(full, template_img, item["transformation"], reference)
        sitk.WriteImage(out, dst + ".tmp.nii.gz", useCompression=True)
        os.replace(dst + ".tmp.nii.gz", dst)
        print(f"  {i}/{len(names)} {name} ({time.time() - t0:.0f}s)", flush=True)

    if a.no_eval:
        return
    sys.stdout.flush()
    os.execv(sys.executable, [sys.executable, "-W", "ignore", "-m", "perceiver.scripts.segmentation.evaluate_perceiver_unet",
                              "--predictions-dir", out_dir, "--run-dir", a.run_dir, "--data-dir", a.data_dir,
                              "--raw-dir", a.raw_dir, "--hd95"])


if __name__ == "__main__":
    main()
