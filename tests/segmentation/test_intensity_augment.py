import torch

from perceiver.data.segmentation.gpu_augment import (
    _bias_field,
    _intensity_curve,
    AugmentConfig,
    augment_batch,
    intensity_transform,
)


def _patch():
    torch.manual_seed(0)
    return torch.randn(1, 1, 16, 16, 16)


def test_monotonic_curve_keeps_intensity_order_and_moments():
    x = _patch()
    y = _intensity_curve(x, 4, monotonic=True)
    assert y.shape == x.shape and torch.isfinite(y).all()
    order_x, order_y = x.flatten().argsort(), y.flatten()
    assert (order_y[order_x].diff() >= -1e-5).all()  # non-decreasing along x's order
    assert torch.allclose(y.mean(), x.mean(), atol=1e-4) and torch.allclose(y.std(), x.std(), atol=1e-4)


def test_nonmonotonic_curve_can_reorder_intensities():
    x = _patch()
    reordered = 0
    for seed in range(10):
        torch.manual_seed(seed)
        y = _intensity_curve(x, 4, monotonic=False).flatten()
        reordered += bool((y[x.flatten().argsort()].diff() < -1e-4).any())
    assert reordered >= 8


def test_bias_field_is_smooth_and_multiplicative():
    x = _patch() + 5.0  # positive intensities above the minimum
    y = _bias_field(x, 0.3, 4)
    lo = x.amin()
    above = (x - lo) > 1e-3
    ratio = (y - lo) / (x - lo).clamp_min(1e-3)
    assert torch.isfinite(y).all() and (ratio[above] > 0).all()
    assert torch.allclose(y[~above], x[~above])  # the minimum stays where it is
    # neighbouring voxels get nearly the same factor (smooth field)
    assert (ratio[..., 1:] - ratio[..., :-1]).abs()[(x - lo)[..., 1:] > 1].median() < 0.1


def test_strong_intensity_config_runs_and_keeps_labels():
    cfg = AugmentConfig(p_shift=1.0, p_bias_field=1.0, p_intensity_curve=1.0, p_brightness=0.3, p_contrast=0.3)
    img = torch.randn(2, 1, 20, 20, 20)
    lbl = torch.randint(0, 16, (2, 20, 20, 20))
    a, b = augment_batch(img, lbl, (16, 16, 16), AugmentConfig(p_rotate=0, p_scale=0, **{
        k: getattr(cfg, k) for k in ("p_shift", "p_bias_field", "p_intensity_curve")}))
    assert a.shape == (2, 1, 16, 16, 16) and torch.isfinite(a).all()
    assert torch.equal(b, lbl[:, 2:18, 2:18, 2:18])  # intensity changes never touch the labels
    out = intensity_transform(img, cfg)
    assert out.shape == img.shape and not torch.equal(out, img)
