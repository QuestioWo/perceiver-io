import numpy as np
import SimpleITK as sitk
import torch

from perceiver.data.segmentation.amos import extract_crop, preprocess_case, probabilities_to_original
from perceiver.data.segmentation.gpu_augment import AugmentConfig, center_crop_batch, spatial_transform
from perceiver.model.segmentation.losses import DeepSupervisionLoss, DiceCELoss
from perceiver.model.segmentation.perceiver_unet import PerceiverUNet, PerceiverUNetConfig
from perceiver.model.segmentation.sliding_window import sliding_window_inference

TINY = dict(stage_channels=(4, 8, 8, 16), encoder_blocks=(1, 1, 1, 1), num_latents=8, latent_channels=16,
            num_latent_layers=1, num_heads=2, num_cross_attention_heads=2, num_frequency_bands=2,
            read_stages=(2, 3), write_stages=(3, 2), deep_supervision_levels=3, num_classes=5)


def test_forward_backward_shapes():
    m = PerceiverUNet(PerceiverUNetConfig(**TINY))
    x = torch.randn(2, 1, 16, 24, 32)
    outs = m(x)
    assert [tuple(o.shape) for o in outs] == [(2, 5, 16, 24, 32), (2, 5, 8, 12, 16), (2, 5, 4, 6, 8)]
    y = torch.randint(0, 5, (2, 16, 24, 32))
    DeepSupervisionLoss(DiceCELoss())(outs, y).backward()
    # zero-initialised write projections still receive gradient
    assert m.write["2"].out[1].weight.grad.abs().sum() > 0
    m.eval()
    assert len(m(x)) == 1


def test_write_is_identity_at_init():
    torch.manual_seed(0)
    with_p = PerceiverUNet(PerceiverUNetConfig(**TINY)).eval()
    without = PerceiverUNet(PerceiverUNetConfig(**{**TINY, "use_perceiver": False})).eval()
    without.load_state_dict({k: v for k, v in with_p.state_dict().items() if k in without.state_dict()})
    x = torch.randn(1, 1, 16, 16, 16)
    assert torch.allclose(with_p(x)[0], without(x)[0], atol=1e-5)


def test_spatial_transform_identity_is_center_crop():
    img = torch.randn(2, 1, 20, 22, 24)
    lbl = torch.randint(0, 4, (2, 20, 22, 24))
    a_img, a_lbl = spatial_transform(img, lbl, (12, 12, 16), AugmentConfig(), train=False)
    b_img, b_lbl = center_crop_batch(img, lbl, (12, 12, 16))
    assert torch.allclose(a_img, b_img, atol=1e-5) and torch.equal(a_lbl, b_lbl)


def test_sliding_window_reconstructs_pointwise_model():
    img = torch.rand(1, 1, 37, 29, 41)

    def predict(x):  # logits = one-hot of (x > 0.5)
        return torch.cat([(x <= 0.5).float(), (x > 0.5).float()], dim=1) * 10

    logits = sliding_window_inference(predict, img, (16, 16, 16), 2, accumulate_dtype=torch.float32)
    assert torch.equal(logits.argmax(0), (img[0, 0] > 0.5).long())


def test_extract_crop_pads_outside():
    a = np.arange(27).reshape(3, 3, 3)
    c = extract_crop(a, (0, 0, 0), (3, 3, 3), -1)
    assert c[0, 0, 0] == -1 and c[1, 1, 1] == a[0, 0, 0]


def test_preprocess_roundtrip_restores_original_grid(tmp_path):
    rng = np.random.default_rng(0)
    lab = np.zeros((20, 30, 40), np.uint8)
    lab[5:15, 8:20, 10:30] = 3
    lab[2:6, 2:6, 2:6] = 7
    img = (lab.astype(np.float32) * 100 - 1000 + rng.normal(0, 5, lab.shape)).astype(np.float32)
    for direction in [(1, 0, 0, 0, 1, 0, 0, 0, 1), (-1, 0, 0, 0, -1, 0, 0, 0, 1), (0, 1, 0, 1, 0, 0, 0, 0, -1)]:
        im, lb = sitk.GetImageFromArray(img), sitk.GetImageFromArray(lab)
        for o in (im, lb):
            o.SetSpacing((0.8, 0.9, 2.0))
            o.SetOrigin((10.0, -5.0, 3.0))
            o.SetDirection(direction)
        ip, lp = str(tmp_path / "amos_0001.nii.gz"), str(tmp_path / "amos_0001_label.nii.gz")
        sitk.WriteImage(im, ip)
        sitk.WriteImage(lb, lp)
        case = preprocess_case(ip, lp, target_spacing_xyz=(0.8, 0.9, 2.0))  # same spacing: exact inverse
        onehot = torch.nn.functional.one_hot(torch.from_numpy(case["label"]).long(), 16).permute(3, 0, 1, 2).float()
        back = probabilities_to_original(onehot, case["meta"], sitk.ReadImage(ip))
        assert np.array_equal(sitk.GetArrayFromImage(back), lab), direction


def test_roundtrip_with_spacing_change_keeps_slices_aligned(tmp_path):
    # thick-slice CT (5 mm) resampled to 1.5 mm and back: slabs near the far end must land on the same slices
    lab = np.zeros((41, 24, 24), np.uint8)
    lab[30:35, 6:18, 6:18] = 4
    lab[3:6, 6:18, 6:18] = 9
    im, lb = sitk.GetImageFromArray((lab * 100.0 - 1000).astype(np.float32)), sitk.GetImageFromArray(lab)
    for o in (im, lb):
        o.SetSpacing((0.7, 0.7, 5.0))
        o.SetOrigin((-3.0, 2.0, 7.0))
    ip, lp = str(tmp_path / "amos_0002.nii.gz"), str(tmp_path / "amos_0002_label.nii.gz")
    sitk.WriteImage(im, ip)
    sitk.WriteImage(lb, lp)
    case = preprocess_case(ip, lp, target_spacing_xyz=(1.5, 1.5, 1.5))
    onehot = torch.nn.functional.one_hot(torch.from_numpy(case["label"]).long(), 16).permute(3, 0, 1, 2).float()
    back = sitk.GetArrayFromImage(probabilities_to_original(onehot, case["meta"], sitk.ReadImage(ip)))
    for c in (4, 9):  # z extent of every organ is recovered exactly
        zs = np.nonzero((back == c).any(axis=(1, 2)))[0]
        assert (zs.min(), zs.max()) == tuple(np.nonzero((lab == c).any(axis=(1, 2)))[0][[0, -1]]), c
    assert (back == lab).mean() > 0.99


def test_metrics_dice_and_hd95():
    from perceiver.model.segmentation.metrics import dice_per_class, hd95

    t = np.zeros((20, 20, 20), np.uint8)
    t[5:15, 5:15, 5:15] = 1
    p = np.roll(t, 2, axis=2)
    d = dice_per_class(p, t, 3)
    assert abs(d[0] - 0.8) < 1e-9 and np.isnan(d[1])
    assert abs(hd95(p == 1, t == 1, (1.0, 1.0, 0.5)) - 1.0) < 1e-6  # 2 voxels shift at 0.5 mm


def test_surface_metrics_nsd():
    from perceiver.model.segmentation.metrics import surface_metrics

    t = np.zeros((30, 30, 30), bool)
    t[5:25, 5:25, 5:25] = True
    assert surface_metrics(t, t, (1.0, 1.0, 1.0)) == (0.0, 1.0)
    shifted = np.roll(t, 3, axis=2)  # 3 mm shift: the two faces across the shift leave a 1 mm tolerance, all within 3 mm
    hd, nsd1 = surface_metrics(shifted, t, (1.0, 1.0, 1.0), 1.0)
    _, nsd3 = surface_metrics(shifted, t, (1.0, 1.0, 1.0), 3.0)
    assert hd == 3.0 and 0.5 < nsd1 < 0.8 and nsd3 == 1.0  # faces parallel to the shift still touch
    assert surface_metrics(t, np.zeros_like(t), (1.0, 1.0, 1.0))[1] == 0.0


def test_left_right_mirror_swaps_left_right_labels():
    # x (last axis) is left-right; class 2 (right kidney) on the low-x side, 3 (left kidney) on the high-x side
    img = torch.zeros(2, 1, 8, 8, 16)
    lbl = torch.zeros(2, 8, 8, 16, dtype=torch.long)
    lbl[..., 2:6], lbl[..., 10:14] = 2, 3
    img[..., 2:6] = 1.0
    off = AugmentConfig(p_rotate=0, p_scale=0, p_mirror=(0.0, 0.0, 0.0))
    on = AugmentConfig(p_rotate=0, p_scale=0, p_mirror=(0.0, 0.0, 1.0))
    a_img, a_lbl = spatial_transform(img, lbl, (8, 8, 16), off, train=True)
    b_img, b_lbl = spatial_transform(img, lbl, (8, 8, 16), on, train=True)
    assert torch.equal(a_lbl, lbl) and torch.allclose(a_img, img, atol=1e-5)
    assert torch.allclose(b_img, img.flip(-1), atol=1e-5)  # image mirrored
    # the mirrored body's right side is the low-x side again, so the swapped labels keep the original layout
    assert torch.equal(b_lbl, lbl)


def test_position_only_write_queries():
    m = PerceiverUNet(PerceiverUNetConfig(**{**TINY, "write_query": "position"}))
    x = torch.randn(2, 1, 16, 16, 16)
    outs = m(x)
    DeepSupervisionLoss(DiceCELoss())(outs, torch.randint(0, 5, (2, 16, 16, 16))).backward()
    assert m.write["2"].query[1].weight.shape[1] == 3 + 6 * TINY["num_frequency_bands"]
