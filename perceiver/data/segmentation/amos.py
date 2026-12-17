"""AMOS22 preprocessing, in-memory case store and random patch sampling for patch-based 3D training.

Replaces the 2023 pipeline (affine co-registration of every scan to one template, resize to 256x256x220,
per-scan min-max scaling) with an nnU-Net-style one:

* reorient to LPS, crop to the body, resample to a fixed physical spacing (default 1.5 mm isotropic);
* CT kept in Hounsfield units and normalised at load time (clip to the 0.5/99.5 percentiles of training-set
  foreground voxels, z-score with their mean/std); MRI z-scored per scan inside the body;
* every step is recorded so predictions can be mapped back onto the original scan grid exactly.
"""

import json
import os
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import SimpleITK as sitk
import torch

AMOS_LABELS = {
    0: "background",
    1: "spleen",
    2: "right kidney",
    3: "left kidney",
    4: "gall bladder",
    5: "esophagus",
    6: "liver",
    7: "stomach",
    8: "aorta",
    9: "postcava",
    10: "pancreas",
    11: "right adrenal gland",
    12: "left adrenal gland",
    13: "duodenum",
    14: "bladder",
    15: "prostate/uterus",
}
NUM_CLASSES = len(AMOS_LABELS)
ORIENTATION = "LPS"
FG_SAMPLES_PER_CLASS = 1000


def case_id(path: str) -> str:
    return os.path.basename(path).split(".")[0]


def modality_of(cid: str) -> str:
    """AMOS: case numbers <= 500 are CT, > 500 are MRI."""
    return "ct" if int(cid.split("_")[-1]) <= 500 else "mri"


# ----------------------------------------------------------------------------------------------------------------
# Preprocessing (one case)
# ----------------------------------------------------------------------------------------------------------------


def _body_bbox(arr: np.ndarray, modality: str, label: Optional[np.ndarray], margin: int = 8):
    if modality == "ct":
        mask = arr > -500
    else:
        hi = np.percentile(arr, 99.5)
        mask = arr > 0.05 * hi
    if label is not None:
        mask |= label > 0
    if not mask.any():
        return tuple((0, s) for s in arr.shape)
    idx = [np.where(mask.any(axis=tuple(a for a in range(3) if a != ax)))[0] for ax in range(3)]
    return tuple((max(0, int(i[0]) - margin), min(s, int(i[-1]) + 1 + margin)) for i, s in zip(idx, arr.shape))


def _resample(img: sitk.Image, spacing_xyz: Sequence[float], interpolator, default_value: float) -> sitk.Image:
    size = [max(1, int(round(sz * sp / tsp))) for sz, sp, tsp in zip(img.GetSize(), img.GetSpacing(), spacing_xyz)]
    return sitk.Resample(
        img, size, sitk.Transform(), interpolator, img.GetOrigin(), tuple(spacing_xyz), img.GetDirection(),
        default_value, img.GetPixelID(),
    )


def preprocess_case(
    image_path: str,
    label_path: Optional[str],
    target_spacing_xyz: Sequence[float] = (1.5, 1.5, 1.5),
    fg_samples_per_class: int = FG_SAMPLES_PER_CLASS,
    seed: int = 0,
) -> Dict:
    """Returns dict(image (z,y,x) int16 HU for CT / float16 z-score for MRI, label uint8 or None, meta, fg)."""
    cid = case_id(image_path)
    modality = modality_of(cid)
    img = sitk.ReadImage(image_path, sitk.sitkFloat32)
    meta = {
        "case_id": cid,
        "modality": modality,
        "orig_size": list(img.GetSize()),
        "orig_spacing": list(img.GetSpacing()),
        "orig_origin": list(img.GetOrigin()),
        "orig_direction": list(img.GetDirection()),
        "orig_orientation": sitk.DICOMOrientImageFilter.GetOrientationFromDirectionCosines(img.GetDirection()),
    }
    lbl = None
    if label_path is not None:
        lbl = sitk.ReadImage(label_path, sitk.sitkUInt8)
        if lbl.GetSize() != img.GetSize():
            raise ValueError(f"{cid}: label size {lbl.GetSize()} != image size {img.GetSize()}")
        # labels sometimes carry slightly different header floats; use the image geometry
        lbl.CopyInformation(img)
        lbl = sitk.DICOMOrient(lbl, ORIENTATION)
    img = sitk.DICOMOrient(img, ORIENTATION)

    arr = sitk.GetArrayViewFromImage(img)
    larr = sitk.GetArrayViewFromImage(lbl) if lbl is not None else None
    (z0, z1), (y0, y1), (x0, x1) = _body_bbox(arr, modality, larr)
    meta["reoriented_size"] = list(img.GetSize())
    meta["crop_zyx"] = [[z0, z1], [y0, y1], [x0, x1]]
    img = img[x0:x1, y0:y1, z0:z1]
    if lbl is not None:
        lbl = lbl[x0:x1, y0:y1, z0:z1]

    pad_value = -1024.0 if modality == "ct" else 0.0
    img = _resample(img, target_spacing_xyz, sitk.sitkBSpline, pad_value)
    if lbl is not None:
        label_interp = getattr(sitk, "sitkLabelLinear", sitk.sitkNearestNeighbor)
        lbl = _resample(lbl, target_spacing_xyz, label_interp, 0)
    meta["prep_spacing"] = list(target_spacing_xyz)
    meta["prep_size"] = list(img.GetSize())

    arr = sitk.GetArrayFromImage(img)
    if modality == "ct":
        image = np.clip(np.rint(arr), -1024, 3071).astype(np.int16)
    else:
        body = arr > 0.05 * np.percentile(arr, 99.5)
        vals = arr[body] if body.any() else arr.ravel()
        lo, hi = np.percentile(vals, [0.5, 99.5])
        arr = np.clip(arr, lo, hi)
        vals = np.clip(vals, lo, hi)
        image = ((arr - vals.mean()) / max(vals.std(), 1e-6)).astype(np.float16)

    out = {"image": image, "label": None, "meta": meta, "fg_coords": None, "fg_class": None, "ct_fg_sample": None}
    if lbl is not None:
        label = sitk.GetArrayFromImage(lbl).astype(np.uint8)
        label[label >= NUM_CLASSES] = 0
        out["label"] = label
        rng = np.random.default_rng(seed)
        coords, classes = [], []
        for c in np.unique(label):
            if c == 0:
                continue
            idx = np.argwhere(label == c)
            if len(idx) > fg_samples_per_class:
                idx = idx[rng.choice(len(idx), fg_samples_per_class, replace=False)]
            coords.append(idx.astype(np.int16))
            classes.append(np.full(len(idx), c, dtype=np.uint8))
        out["fg_coords"] = np.concatenate(coords) if coords else np.zeros((0, 3), np.int16)
        out["fg_class"] = np.concatenate(classes) if classes else np.zeros((0,), np.uint8)
        meta["classes_present"] = [int(c) for c in np.unique(label) if c > 0]
        if modality == "ct":
            fg = arr[label > 0]
            if len(fg) > 20000:
                fg = fg[rng.choice(len(fg), 20000, replace=False)]
            out["ct_fg_sample"] = fg.astype(np.float32)
    return out


def save_case(out_dir: str, case: Dict):
    cid = case["meta"]["case_id"]
    arrays = {"image": case["image"]}
    if case["label"] is not None:
        arrays.update(label=case["label"], fg_coords=case["fg_coords"], fg_class=case["fg_class"])
    tmp = os.path.join(out_dir, f"{cid}.tmp.npz")
    np.savez_compressed(tmp, **arrays)
    os.replace(tmp, os.path.join(out_dir, f"{cid}.npz"))
    with open(os.path.join(out_dir, f"{cid}.json"), "w") as f:
        json.dump(case["meta"], f)


# ----------------------------------------------------------------------------------------------------------------
# Mapping predictions back to the original scan
# ----------------------------------------------------------------------------------------------------------------


def _resample_axis(x: torch.Tensor, axis: int, n_out: int, step: float) -> torch.Tensor:
    """Linear interpolation along one axis at input positions 0, step, 2*step, ... (n_out samples, edge-clamped)."""
    n_in = x.shape[axis]
    t = torch.arange(n_out, device=x.device, dtype=torch.float32) * step
    i0 = t.floor().clamp(0, n_in - 1)
    w = (t - i0).clamp(0, 1)
    i0 = i0.long()
    i1 = (i0 + 1).clamp(max=n_in - 1)
    shape = [1] * x.ndim
    shape[axis] = n_out
    w = w.view(shape).to(x.dtype)
    return x.index_select(axis, i0) * (1 - w) + x.index_select(axis, i1) * w


def probabilities_to_original(probs: torch.Tensor, meta: Dict, reference: sitk.Image, exclude_classes=()) -> sitk.Image:
    """Map (C, z, y, x) class scores on the preprocessed grid to a label image on the original scan grid.

    The preprocessed grid shares its first voxel centre with the cropped, LPS-reoriented original grid, so original
    voxel j along an axis lies at preprocessed index j * original_spacing / prep_spacing. Scores are interpolated
    there per class on the GPU (separable trilinear, running argmax), the crop is undone, and the reoriented result
    is resampled (nearest neighbour, identity transform: grids coincide) onto `reference`.
    """
    (z0, z1), (y0, y1), (x0, x1) = meta["crop_zyx"]
    crop_shape = (z1 - z0, y1 - y0, x1 - x0)
    reoriented_ref = sitk.DICOMOrient(reference, ORIENTATION)
    sx, sy, sz = reoriented_ref.GetSpacing()
    px, py, pz = meta["prep_spacing"]
    steps = (sz / pz, sy / py, sx / px)
    best = torch.full(crop_shape, -float("inf"), device=probs.device, dtype=torch.float16)
    arg = torch.zeros(crop_shape, device=probs.device, dtype=torch.uint8)
    for c in range(probs.shape[0]):
        if c in exclude_classes:
            continue
        up = probs[c].float()
        for axis in range(3):
            up = _resample_axis(up, axis, crop_shape[axis], steps[axis])
        up = up.half()
        better = up > best
        best = torch.where(better, up, best)
        arg[better] = c
        del up, better
    rx, ry, rz = meta["reoriented_size"]
    full = np.zeros((rz, ry, rx), dtype=np.uint8)
    full[z0:z1, y0:y1, x0:x1] = arg.cpu().numpy()
    pred = sitk.GetImageFromArray(full)
    pred.CopyInformation(reoriented_ref)
    return sitk.Resample(pred, reference, sitk.Transform(), sitk.sitkNearestNeighbor, 0, sitk.sitkUInt8)


# ----------------------------------------------------------------------------------------------------------------
# In-memory store and patch sampling
# ----------------------------------------------------------------------------------------------------------------


@dataclass
class Case:
    case_id: str
    modality: str
    image: np.ndarray  # (z, y, x) float16, normalised
    label: Optional[np.ndarray]  # (z, y, x) uint8
    fg_coords: np.ndarray
    fg_class: np.ndarray
    pad_value: float


def load_dataset_index(prep_dir: str) -> Dict:
    with open(os.path.join(prep_dir, "dataset.json")) as f:
        return json.load(f)


def normalise(image: np.ndarray, modality: str, ct_stats: Dict) -> np.ndarray:
    if modality == "ct":
        x = np.clip(image.astype(np.float32), ct_stats["clip_low"], ct_stats["clip_high"])
        return ((x - ct_stats["mean"]) / ct_stats["std"]).astype(np.float16)
    return image.astype(np.float16)


def load_cases(
    prep_dir: str, split: str, modalities: Sequence[str] = ("ct", "mri"), limit: Optional[int] = None, verbose=True
) -> List[Case]:
    index = load_dataset_index(prep_dir)
    entries = [e for e in index["cases"] if e["split"] == split and e["modality"] in modalities]
    if limit is not None:
        # keep the modality mix: take every k-th case
        step = max(1, len(entries) // limit)
        entries = entries[::step][:limit]
    cases = []
    for i, e in enumerate(entries):
        with np.load(os.path.join(prep_dir, "cases", f"{e['case_id']}.npz")) as z:
            image = normalise(z["image"], e["modality"], index["ct_normalisation"])
            label = z["label"] if "label" in z else None
            fg_coords = z["fg_coords"] if "fg_coords" in z else np.zeros((0, 3), np.int16)
            fg_class = z["fg_class"] if "fg_class" in z else np.zeros((0,), np.uint8)
        cases.append(Case(e["case_id"], e["modality"], image, label, fg_coords, fg_class, float(image.min())))
        if verbose and (i + 1) % 50 == 0:
            print(f"  loaded {i + 1}/{len(entries)} {split} cases", flush=True)
    return cases


def extract_crop(arr: np.ndarray, center: Sequence[int], size: Sequence[int], pad_value) -> np.ndarray:
    """Crop `size` around `center`, padding with `pad_value` where the crop leaves the volume."""
    out = np.full(size, pad_value, dtype=arr.dtype)
    src, dst = [], []
    for c, s, n in zip(center, size, arr.shape):
        lo = int(c) - s // 2
        a, b = max(lo, 0), min(lo + s, n)
        if b <= a:
            return out
        src.append(slice(a, b))
        dst.append(slice(a - lo, b - lo))
    out[tuple(dst)] = arr[tuple(src)]
    return out


class RandomPatchDataset(torch.utils.data.Dataset):
    """Index i -> a random crop. Deterministic in (seed, start + i), so a resumed run continues the same stream.

    With probability `oversample_fg` the crop is centred on a voxel of a randomly chosen organ present in the case
    (nnU-Net-style foreground oversampling); otherwise the centre is uniform over the volume.
    """

    def __init__(self, cases: List[Case], crop_size: Sequence[int], num_samples: int, oversample_fg: float = 0.33,
                 seed: int = 0, start: int = 0):
        self.cases = cases
        self.crop_size = tuple(int(s) for s in crop_size)
        self.num_samples = num_samples
        self.oversample_fg = oversample_fg
        self.seed = seed
        self.start = start

    def __len__(self):
        return self.num_samples

    def __getitem__(self, i):
        rng = np.random.default_rng([self.seed, self.start + i])
        case = self.cases[rng.integers(len(self.cases))]
        if len(case.fg_class) and rng.random() < self.oversample_fg:
            classes = np.unique(case.fg_class)
            c = classes[rng.integers(len(classes))]
            candidates = case.fg_coords[case.fg_class == c]
            center = candidates[rng.integers(len(candidates))].astype(np.int64)
        else:
            center = np.array([rng.integers(0, n) for n in case.image.shape])
        image = extract_crop(case.image, center, self.crop_size, case.pad_value)
        label = extract_crop(case.label, center, self.crop_size, 0)
        return torch.from_numpy(image)[None], torch.from_numpy(label)
