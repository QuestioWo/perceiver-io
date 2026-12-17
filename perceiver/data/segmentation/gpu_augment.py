"""Batched GPU data augmentation for 3D patches (nnU-Net-like set; mirroring off by default, left-right mirroring
swaps left/right labels).

Spatial: random rotation and scaling via one `affine_grid` / `grid_sample`, which also crops the larger CPU crop
down to the training patch. Intensity: Gaussian noise and blur, brightness, contrast, simulated low resolution and
gamma. Mirroring is off by default because AMOS has left/right organ classes (kidneys, adrenal glands).

Optional scanner / modality variation (off by default): an additive brightness offset, a smooth multiplicative bias
field (MRI coil inhomogeneity, scanner-to-scanner differences) and a random intensity remapping curve (different
reconstruction kernels, vendors and contrast phases; a share of the curves are non-monotonic, reordering tissue
intensities as a change of modality does). Every augmentation is drawn afresh for every patch, so the network never
sees the same input twice: the dataset is enlarged on the fly, with nothing extra stored.
"""

import math
from dataclasses import dataclass
from typing import Sequence, Tuple

import torch
import torch.nn.functional as F


@dataclass
class AugmentConfig:
    p_rotate: float = 0.2
    max_rotation_deg: Tuple[float, float, float] = (30.0, 15.0, 15.0)  # about z (axial plane), y, x
    p_scale: float = 0.2
    scale_range: Tuple[float, float] = (0.7, 1.4)
    p_noise: float = 0.1
    noise_std: Tuple[float, float] = (0.0, 0.1)
    p_blur: float = 0.2
    blur_sigma: Tuple[float, float] = (0.5, 1.0)
    p_brightness: float = 0.15
    brightness_range: Tuple[float, float] = (0.75, 1.25)
    p_contrast: float = 0.15
    contrast_range: Tuple[float, float] = (0.75, 1.25)
    p_lowres: float = 0.25
    lowres_range: Tuple[float, float] = (0.5, 1.0)
    p_gamma: float = 0.3
    gamma_range: Tuple[float, float] = (0.7, 1.5)
    p_gamma_inverted: float = 0.1
    p_mirror: Tuple[float, float, float] = (0.0, 0.0, 0.0)  # per axis (z, y, x); x is left-right (LPS)
    # label pairs exchanged when a sample is mirrored left-right (AMOS: kidneys 2/3, adrenal glands 11/12)
    lr_swap_pairs: Tuple[Tuple[int, int], ...] = ((2, 3), (11, 12))
    # scanner / modality variation (off by default)
    p_shift: float = 0.0  # additive brightness offset, in normalised intensity units
    shift_range: Tuple[float, float] = (-0.2, 0.2)
    p_bias_field: float = 0.0  # smooth multiplicative field
    bias_field_strength: Tuple[float, float] = (0.05, 0.3)  # standard deviation of the log field
    bias_field_grid: int = 4  # random control values per axis, interpolated over the patch
    p_intensity_curve: float = 0.0  # random piecewise-linear remapping of the intensity range
    intensity_curve_points: int = 4  # interior knots
    p_curve_nonmonotonic: float = 0.25  # share of remappings that may reorder intensities


def _uniform(n, lo, hi, device):
    return torch.rand(n, device=device) * (hi - lo) + lo


def _rotation_matrices(angles: torch.Tensor) -> torch.Tensor:
    """angles (B, 3) radians about z, y, x (array axes) -> (B, 3, 3) acting on (x, y, z) column vectors."""
    az, ay, ax = angles.unbind(-1)
    b = angles.shape[0]
    one, zero = torch.ones_like(az), torch.zeros_like(az)

    def m(*rows):
        return torch.stack([torch.stack(r, -1) for r in rows], -2)

    # rotations about the array z axis act in the (x, y) plane, etc.
    rz = m((az.cos(), -az.sin(), zero), (az.sin(), az.cos(), zero), (zero, zero, one))
    ry = m((ay.cos(), zero, ay.sin()), (zero, one, zero), (-ay.sin(), zero, ay.cos()))
    rx = m((one, zero, zero), (zero, ax.cos(), -ax.sin()), (zero, ax.sin(), ax.cos()))
    return rz @ ry @ rx if b else rz


@torch.no_grad()
def spatial_transform(image, label, out_size: Sequence[int], cfg: AugmentConfig, train: bool = True):
    """image (B,1,Z,Y,X) float, label (B,Z,Y,X) integer -> (B,1,*out) and (B,*out) long, centre-aligned."""
    b = image.shape[0]
    dev = image.device
    in_zyx = torch.tensor(image.shape[2:], device=dev, dtype=torch.float32)
    out_zyx = torch.tensor(out_size, device=dev, dtype=torch.float32)

    angles = torch.zeros(b, 3, device=dev)
    scale = torch.ones(b, device=dev)
    flips = torch.ones(b, 3, device=dev)
    if train:
        rot = torch.rand(b, device=dev) < cfg.p_rotate
        max_rad = torch.tensor(cfg.max_rotation_deg, device=dev) * math.pi / 180
        angles = (torch.rand(b, 3, device=dev) * 2 - 1) * max_rad * rot[:, None]
        sc = torch.rand(b, device=dev) < cfg.p_scale
        scale = torch.where(sc, _uniform(b, *cfg.scale_range, dev), scale)
        p_mirror = torch.tensor(cfg.p_mirror, device=dev)
        flips = torch.where(torch.rand(b, 3, device=dev) < p_mirror, -1.0, 1.0)

    # voxel-space map from output to input (x, y, z order for affine_grid), centred: rotate, then zoom (scale > 1
    # zooms in, i.e. samples a smaller input region)
    rot = _rotation_matrices(angles)
    flip_xyz = torch.diag_embed(flips.flip(-1))
    m_vox = rot @ flip_xyz / scale[:, None, None]
    in_xyz, out_xyz = in_zyx.flip(0), out_zyx.flip(0)
    theta = torch.diag(1.0 / in_xyz) @ m_vox @ torch.diag(out_xyz)
    theta = torch.cat([theta, torch.zeros(b, 3, 1, device=dev)], dim=-1)
    grid = F.affine_grid(theta, (b, 1, *out_size), align_corners=False)
    img = F.grid_sample(image.float(), grid, mode="bilinear", padding_mode="border", align_corners=False)
    lbl = F.grid_sample(label[:, None].float(), grid, mode="nearest", padding_mode="zeros", align_corners=False)
    lbl = lbl[:, 0].long()
    if train and cfg.p_mirror[2] > 0 and cfg.lr_swap_pairs:
        lbl = swap_left_right(lbl, flips[:, 2] < 0, cfg.lr_swap_pairs)
    return img, lbl


def swap_left_right(label: torch.Tensor, which: torch.Tensor, pairs) -> torch.Tensor:
    """Exchange left/right class indices in the samples selected by boolean `which` (B,)."""
    lut = torch.arange(256, device=label.device)  # labels come from uint8 volumes
    for a, b in pairs:
        lut[a], lut[b] = b, a
    swapped = lut[label]
    return torch.where(which.view(-1, *([1] * (label.ndim - 1))), swapped, label)


def _gaussian_blur(x: torch.Tensor, sigma: float) -> torch.Tensor:
    radius = max(1, int(math.ceil(3 * sigma)))
    t = torch.arange(-radius, radius + 1, device=x.device, dtype=x.dtype)
    k = torch.exp(-0.5 * (t / sigma) ** 2)
    k = k / k.sum()
    for dim in range(3):
        shape = [1, 1, 1, 1, 1]
        shape[2 + dim] = -1
        pad = [0, 0, 0, 0, 0, 0]
        pad[2 * (2 - dim)] = pad[2 * (2 - dim) + 1] = radius
        x = F.conv3d(F.pad(x, pad, mode="replicate"), k.view(shape))
    return x


def _bias_field(x: torch.Tensor, strength: float, grid: int) -> torch.Tensor:
    """Multiply the intensities above the sample's minimum by a smooth random field exp(g), g ~ N(0, strength^2)
    at grid^3 control points, interpolated trilinearly."""
    g = torch.randn(1, 1, grid, grid, grid, device=x.device, dtype=x.dtype) * strength
    field = torch.exp(F.interpolate(g, size=x.shape[2:], mode="trilinear", align_corners=True))
    lo = x.amin()
    return (x - lo) * field + lo


def _intensity_curve(x: torch.Tensor, points: int, monotonic: bool) -> torch.Tensor:
    """Remap intensities through a random piecewise-linear curve with `points` interior knots (uniform in the
    sample's range), then restore the sample's mean and standard deviation."""
    lo, hi = x.amin(), x.amax()
    t = ((x - lo) / (hi - lo + 1e-7)).clamp(0, 1)
    if monotonic:
        inner = torch.rand(points, device=x.device, dtype=x.dtype).sort().values
        ys = torch.cat([inner.new_zeros(1), inner, inner.new_ones(1)])
    else:
        ys = torch.rand(points + 2, device=x.device, dtype=x.dtype)
    u = t * (points + 1)
    seg = u.floor().long().clamp(max=points)
    frac = u - seg
    y = ys[seg] * (1 - frac) + ys[seg + 1] * frac
    y = y * (hi - lo) + lo
    return (y - y.mean()) / (y.std() + 1e-8) * x.std() + x.mean()


@torch.no_grad()
def intensity_transform(x: torch.Tensor, cfg: AugmentConfig) -> torch.Tensor:
    """x (B,1,Z,Y,X) normalised float32, augmented per sample."""
    b = x.shape[0]
    out = []
    for i in range(b):
        xi = x[i : i + 1]
        r = torch.rand(8).tolist()
        if cfg.p_bias_field or cfg.p_intensity_curve or cfg.p_shift:  # acquisition effects first (no extra
            r2 = torch.rand(3).tolist()  # random draws when off, so runs without them are unchanged)
            if r2[0] < cfg.p_bias_field:
                xi = _bias_field(xi, _uniform(1, *cfg.bias_field_strength, "cpu").item(), cfg.bias_field_grid)
            if r2[1] < cfg.p_intensity_curve:
                monotonic = torch.rand(1).item() >= cfg.p_curve_nonmonotonic
                xi = _intensity_curve(xi, cfg.intensity_curve_points, monotonic)
            if r2[2] < cfg.p_shift:
                xi = xi + _uniform(1, *cfg.shift_range, "cpu").item()
        if r[0] < cfg.p_noise:
            std = _uniform(1, *cfg.noise_std, "cpu").item()
            xi = xi + torch.randn_like(xi) * std
        if r[1] < cfg.p_blur:
            xi = _gaussian_blur(xi, _uniform(1, *cfg.blur_sigma, "cpu").item())
        if r[2] < cfg.p_brightness:
            xi = xi * _uniform(1, *cfg.brightness_range, "cpu").item()
        if r[3] < cfg.p_contrast:
            mean, lo, hi = xi.mean(), xi.min(), xi.max()
            xi = ((xi - mean) * _uniform(1, *cfg.contrast_range, "cpu").item() + mean).clamp(lo, hi)
        if r[4] < cfg.p_lowres:
            size = xi.shape[2:]
            zoom = _uniform(1, *cfg.lowres_range, "cpu").item()
            small = [max(1, int(round(s * zoom))) for s in size]
            xi = F.interpolate(F.interpolate(xi, size=small, mode="nearest"), size=size, mode="trilinear", align_corners=False)
        if r[5] < cfg.p_gamma_inverted or r[6] < cfg.p_gamma:
            invert = r[5] < cfg.p_gamma_inverted
            if invert:
                xi = -xi
            mean, std = xi.mean(), xi.std()
            lo, hi = xi.min(), xi.max()
            gamma = _uniform(1, *cfg.gamma_range, "cpu").item()
            xi = ((xi - lo) / (hi - lo + 1e-7)) ** gamma * (hi - lo + 1e-7) + lo
            xi = (xi - xi.mean()) / (xi.std() + 1e-8) * std + mean
            if invert:
                xi = -xi
        out.append(xi)
    return torch.cat(out)


@torch.no_grad()
def augment_batch(image, label, out_size: Sequence[int], cfg: AugmentConfig):
    image, label = spatial_transform(image, label, out_size, cfg, train=True)
    return intensity_transform(image, cfg), label


@torch.no_grad()
def center_crop_batch(image, label, out_size: Sequence[int]):
    starts = [(s - o) // 2 for s, o in zip(image.shape[2:], out_size)]
    sl = tuple(slice(a, a + o) for a, o in zip(starts, out_size))
    return image[(slice(None), slice(None)) + sl].float(), label[(slice(None),) + sl].long()
