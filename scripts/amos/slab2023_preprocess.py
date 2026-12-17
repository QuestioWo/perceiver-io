"""Preprocess AMOS22 for the 2023 slab model as the dissertation's MICCAILoader did, in parallel.

Every scan goes through common.coregister_image_and_label (the 2023 code, unchanged): RPI reorientation, cubic zoom
to the template's spacing, affine mutual-information registration to the template, resampling onto its grid.

The template ("coregistration image") is the largest training scan padded to the dataset's largest world extent
and resized to IMAGE_SIZE. MICCAILoader._prepare_coregistration_image builds it by first upsampling that scan to the
finest spacing in the dataset (a 1.2 G-voxel float64 array, ~30 GB of RAM in copies); here the same grid (size,
spacing, origin, direction, from the same formulas and rounding) is computed directly and the scan is resampled onto
it with cubic B-splines and the same -2048 padding value. Only the template image is used afterwards.

Images are written as float32 (the 2023 loader reads them as float32 anyway). Output layout is the one MICCAILoader
expects (dataset.json + *_preprocessed folders + empty raw folders):

    python scripts/amos/slab2023_preprocess.py --amos /mnt/d/datasets/amos22 --out /mnt/d/datasets/amos22_slab2023 \
        [--workers 4] [--limit N]
"""

import argparse
import json
import math
import os
import shutil
import sys
import time
from multiprocessing import get_context

import numpy as np
import SimpleITK as sitk

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO)

from perceiver.data.segmentation.common import ImageInfo, coregister_image_and_label  # noqa: E402
from perceiver.data.segmentation.miccai import COREGISTRATION_IMAGE_FILENAME, IMAGE_SIZE, MICCAILoader  # noqa: E402

ORIENT = "RPI"


def oriented_header(path):
    r = sitk.ImageFileReader()
    r.SetFileName(path)
    r.ReadImageInformation()
    img = sitk.Image(r.GetSize(), sitk.sitkUInt8)
    img.SetSpacing(r.GetSpacing())
    img.SetOrigin(r.GetOrigin())
    img.SetDirection(r.GetDirection())
    return sitk.DICOMOrient(img, ORIENT)


def _zoom_size(size_xyz, factors_zyx):
    """Output size of scipy.ndimage.zoom (int(round(n * f)) per axis) for an sitk size and zyx zoom factors."""
    shape_zyx = [int(round(n * f)) for n, f in zip(size_xyz[::-1], factors_zyx)]
    return shape_zyx[::-1]


def template_grid(scan, info):
    """The grid MICCAILoader._prepare_coregistration_image produces for the template scan (same formulas)."""
    sp, size, origin = scan.GetSpacing(), list(scan.GetSize()), list(scan.GetOrigin())
    direction = np.array(scan.GetDirection()).reshape(3, 3)
    # 1. zoom to the finest spacings (origin kept, spacing set)
    f = (sp[2] / info.spacing_depth, sp[0] / info.spacing_width_height, sp[0] / info.spacing_width_height)
    size = _zoom_size(size, f)
    sp = [info.spacing_width_height, info.spacing_width_height, info.spacing_depth]

    def pad(lower, upper):  # sitk.ConstantPad: origin moves by lower * spacing along each axis
        nonlocal size, origin
        origin = list(np.array(origin) - direction @ (np.array(lower) * np.array(sp)))
        size = [n + lo + up for n, lo, up in zip(size, lower, upper)]

    # 2. pad to the largest world width/height/depth (only if both in-plane differences are positive)
    dw = ((info.world_size_width_height - size[0] * sp[0]) / sp[0]) / 2
    dh = ((info.world_size_width_height - size[1] * sp[1]) / sp[1]) / 2
    dd = ((info.world_size_depth - size[2] * sp[2]) / sp[2]) / 2
    if dw > 0 and dh > 0:
        pad([math.floor(dw), math.floor(dh), math.floor(dd)], [math.ceil(dw), math.ceil(dh), math.ceil(dd)])
    # 3. pad depth to IMAGE_SIZE's aspect ratio
    required_depth = IMAGE_SIZE[0] * (size[0] / IMAGE_SIZE[1])
    if required_depth < size[2]:
        raise ValueError(f"IMAGE_SIZE is too short for scans: {required_depth} < {size[2]}")
    d = (required_depth - size[2]) / 2
    pad([0, 0, math.floor(d)], [0, 0, math.ceil(d)])
    # 4. zoom down to IMAGE_SIZE (spacing from the padded size, origin kept)
    swh = max(IMAGE_SIZE[1], IMAGE_SIZE[2]) / max(size[0], size[1])
    new_spacing = [n * s / nn for nn, n, s in zip(IMAGE_SIZE[::-1], size, sp)]
    size = _zoom_size(size, (IMAGE_SIZE[0] / size[2], swh, swh))
    ref = sitk.Image(size, sitk.sitkFloat64)
    ref.SetSpacing(new_spacing)
    ref.SetOrigin(origin)
    ref.SetDirection(scan.GetDirection())
    return ref


def build_template(amos, training, out):
    """MICCAILoader._find_coregistration_scan (headers only) + the template grid, resampled in one step."""
    info = ImageInfo()
    largest, best = 0, None
    for e in training:
        img = oriented_header(os.path.join(amos, e["image"]))
        w, h, d = (img.GetWidth() * img.GetSpacing()[0], img.GetHeight() * img.GetSpacing()[1],
                   img.GetDepth() * img.GetSpacing()[2])
        if w * h * d > largest:
            largest, best = w * h * d, e
        info.size_width_height = max(img.GetWidth(), img.GetHeight(), info.size_width_height)
        info.size_depth = max(img.GetDepth(), info.size_depth)
        info.spacing_width_height = min(img.GetSpacing()[0], img.GetSpacing()[1], info.spacing_width_height)
        info.spacing_depth = min(img.GetSpacing()[2], info.spacing_depth)
        info.world_size_width_height = max(h, w, info.world_size_width_height)
        info.world_size_depth = max(d, info.world_size_depth)
    scan = sitk.DICOMOrient(sitk.ReadImage(os.path.join(amos, best["image"]), sitk.sitkFloat64), ORIENT)
    ref = template_grid(scan, info)
    template = sitk.Resample(scan, ref, sitk.Transform(), sitk.sitkBSpline, -2048.0, sitk.sitkFloat64)
    path = os.path.join(out, MICCAILoader.IMAGES_TR_PREPROCESSED, COREGISTRATION_IMAGE_FILENAME + ".nii.gz")
    sitk.WriteImage(template, path)
    print(f"template: {os.path.basename(best['image'])} -> size {template.GetSize()} spacing "
          f"{tuple(round(v, 3) for v in template.GetSpacing())} origin {tuple(round(v, 1) for v in template.GetOrigin())}",
          flush=True)


def process_case(job):
    amos, out, entry, img_dir, lbl_dir = job
    name = os.path.basename(entry["image"])
    dst = os.path.join(out, img_dir, name)
    if os.path.exists(dst.replace(".nii.gz", "_metadata.json")):
        return name, 0.0
    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(2)
    t = time.time()
    fixed = sitk.ReadImage(os.path.join(out, MICCAILoader.IMAGES_TR_PREPROCESSED, COREGISTRATION_IMAGE_FILENAME + ".nii.gz"),
                           sitk.sitkFloat64)
    img = sitk.ReadImage(os.path.join(amos, entry["image"]), sitk.sitkFloat64)
    seg = sitk.ReadImage(os.path.join(amos, entry["label"]), sitk.sitkUInt8)
    original_size = img.GetSize()
    img, seg = sitk.DICOMOrient(img, ORIENT), sitk.DICOMOrient(seg, ORIENT)
    img, seg, tx, scaling = coregister_image_and_label(img, seg, fixed)
    sitk.WriteImage(sitk.Cast(img, sitk.sitkFloat32), dst + ".tmp.nii.gz", useCompression=True)
    sitk.WriteImage(sitk.Cast(seg, sitk.sitkUInt8), os.path.join(out, lbl_dir, name), useCompression=True)
    sitk.WriteTransform(tx, dst.replace(".nii.gz", "_transformation.tfm"))
    os.replace(dst + ".tmp.nii.gz", dst)
    with open(dst.replace(".nii.gz", "_metadata.json"), "w") as f:
        json.dump({"scaling": scaling, "original_size": original_size}, f)
    return name, time.time() - t


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--amos", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--limit", type=int, default=None)
    a = p.parse_args()

    with open(os.path.join(a.amos, "dataset.json")) as f:
        meta = json.load(f)
    L = MICCAILoader
    for d in (L.IMAGES_TR, L.LABELS_TR, L.IMAGES_VA, L.LABELS_VA, L.IMAGES_TR_PREPROCESSED, L.LABELS_TR_PREPROCESSED,
              L.IMAGES_VA_PREPROCESSED, L.LABELS_VA_PREPROCESSED):
        os.makedirs(os.path.join(a.out, d), exist_ok=True)
    shutil.copy(os.path.join(a.amos, "dataset.json"), os.path.join(a.out, "dataset.json"))
    if not os.path.exists(os.path.join(a.out, L.IMAGES_TR_PREPROCESSED, COREGISTRATION_IMAGE_FILENAME + ".nii.gz")):
        build_template(a.amos, meta["training"], a.out)

    jobs = [(a.amos, a.out, e, L.IMAGES_TR_PREPROCESSED, L.LABELS_TR_PREPROCESSED) for e in meta["training"]]
    jobs += [(a.amos, a.out, e, L.IMAGES_VA_PREPROCESSED, L.LABELS_VA_PREPROCESSED) for e in meta["validation"]]
    jobs = jobs[: a.limit] if a.limit else jobs
    t0 = time.time()
    with get_context("spawn").Pool(a.workers, maxtasksperchild=10) as pool:
        for i, (name, dt) in enumerate(pool.imap_unordered(process_case, jobs), 1):
            print(f"  {i}/{len(jobs)} {name} {dt:.0f}s (elapsed {time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
