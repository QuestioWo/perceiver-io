import torch

from perceiver.data.segmentation.miccai import IMAGE_SIZE, NUM_CLASSES
from perceiver.model.segmentation.segmentation import (
    LitSegmentationMapper,
    SegmentationDecoderConfig,
    SegmentationEncoderConfig,
)


def _mapper(query_mode="input", slabs_start=80, slabs_depth=12, recursive_slices=1, overlap_slices=0, legacy=False):
    enc = SegmentationEncoderConfig(
        num_frequency_bands=4,
        num_cross_attention_heads=2,
        num_cross_attention_qk_channels=16,
        num_cross_attention_v_channels=16,
        num_self_attention_heads=2,
        num_self_attention_layers_per_block=1,
    )
    dec = SegmentationDecoderConfig(
        num_cross_attention_heads=2,
        num_cross_attention_qk_channels=16,
        num_cross_attention_v_channels=16,
        num_output_query_channels=16 if query_mode == "input" else None,
        query_mode=query_mode,
    )
    return LitSegmentationMapper(
        enc,
        dec,
        num_latents=8,
        num_latent_channels=16,
        recursive_slices=recursive_slices,
        overlap_slices=overlap_slices,
        slabs_size=4,
        slabs_depth=slabs_depth,
        slabs_start=slabs_start,
        legacy_input_offset_bug=legacy,
    )


def test_slab_inputs_are_aligned_with_labels():
    """The slab loop must feed the network the same slices whose labels it is scored against."""
    m = _mapper(slabs_start=80, slabs_depth=12, recursive_slices=0)
    seen = []

    class FakeModel(torch.nn.Module):
        def forward(self, slab):
            seen.append(slab[..., 0].clone())  # first slice of each slab (no recursive channels)
            return torch.zeros(slab.shape[0], IMAGE_SIZE[1] * IMAGE_SIZE[2] * 4, NUM_CLASSES)

    m.model = FakeModel()
    x = torch.arange(IMAGE_SIZE[0], dtype=torch.float32).expand(1, IMAGE_SIZE[1], IMAGE_SIZE[2], -1).clone()
    y = torch.zeros(1, IMAGE_SIZE[1], IMAGE_SIZE[2], IMAGE_SIZE[0], dtype=torch.uint8)
    m.eval()
    with torch.no_grad():
        logits, y_crop = m({"image": x, "label": y})
    assert y_crop.shape[-1] == 12 and logits.shape[-1] == 12
    # slab i starts at slabs_start + 4 * i
    assert [int(s[0, 0, 0]) for s in seen] == [80, 84, 88]


def test_input_conditioned_queries_are_small_and_differentiable():
    small = _mapper(query_mode="input", slabs_start=0, slabs_depth=4)
    big = _mapper(query_mode="learned", slabs_start=0, slabs_depth=4)
    n_small = sum(p.numel() for p in small.parameters())
    n_big = sum(p.numel() for p in big.parameters())
    assert n_big - n_small > IMAGE_SIZE[1] * IMAGE_SIZE[2] * 4 * NUM_CLASSES * 0.9  # the 262k x 16 query array
    out = small.model(torch.rand(1, IMAGE_SIZE[1], IMAGE_SIZE[2], 4 + 1))
    assert out.shape == (1, IMAGE_SIZE[1] * IMAGE_SIZE[2] * 4, NUM_CLASSES)
    out.mean().backward()
    assert small.model.decoder.output_adapter.query_proj.weight.grad is not None


def test_legacy_flag_reproduces_2023_misalignment():
    """legacy_input_offset_bug=True feeds slices from 0 while labels start at slabs_start (the 2023 behaviour)."""
    m = _mapper(slabs_start=80, slabs_depth=12, recursive_slices=0, legacy=True)
    seen = []

    class FakeModel(torch.nn.Module):
        def forward(self, slab):
            seen.append(slab[..., 0].clone())
            return torch.zeros(slab.shape[0], IMAGE_SIZE[1] * IMAGE_SIZE[2] * 4, NUM_CLASSES)

    m.model = FakeModel()
    x = torch.arange(IMAGE_SIZE[0], dtype=torch.float32).expand(1, IMAGE_SIZE[1], IMAGE_SIZE[2], -1).clone()
    y = torch.zeros(1, IMAGE_SIZE[1], IMAGE_SIZE[2], IMAGE_SIZE[0], dtype=torch.uint8)
    m.eval()
    with torch.no_grad():
        m({"image": x, "label": y})
    assert [int(s[0, 0, 0]) for s in seen] == [0, 4, 8]


def test_slab2023_variants():
    """legacy = 2023 as run (bug, learned queries); fixed differs only by the bug; modern uses the new defaults."""
    from perceiver.scripts.segmentation.train_slab2023 import TRAIN_SPLIT, VARIANTS

    legacy, fixed, modern = VARIANTS["legacy"], VARIANTS["fixed"], VARIANTS["modern"]
    assert legacy["model.legacy_input_offset_bug"] and "model.legacy_input_offset_bug" not in fixed
    assert {k: v for k, v in legacy.items() if k != "model.legacy_input_offset_bug"} == fixed
    assert fixed["model.decoder.query_mode"] == "learned" and modern["model.decoder.query_mode"] == "input"
    for v in VARIANTS.values():
        assert (v["model.slabs_start"], v["model.slabs_depth"], v["model.slabs_size"]) == (40, 140, 4)
    assert TRAIN_SPLIT == {"legacy": "2023", "fixed": "2023", "modern": "all"}
