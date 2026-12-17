import os
import sys

import numpy as np
import SimpleITK as sitk

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "scripts", "amos"))

from perceiver.data.segmentation.common import ImageInfo  # noqa: E402
from perceiver.data.segmentation.miccai import COREGISTRATION_IMAGE_FILENAME, MICCAILoader  # noqa: E402
from slab2023_preprocess import template_grid  # noqa: E402


def test_template_grid_matches_2023_builder(tmp_path):
    """The analytic grid equals what MICCAILoader._prepare_coregistration_image produces (small synthetic scan)."""
    rng = np.random.default_rng(0)
    scan = sitk.GetImageFromArray(rng.normal(size=(30, 60, 50)).astype(np.float32))  # x 50, y 60, z 30
    scan.SetSpacing((2.0, 2.0, 5.0))
    scan.SetOrigin((-40.0, 25.0, 300.0))
    scan = sitk.DICOMOrient(scan, "RPI")
    info = ImageInfo()
    info.spacing_width_height, info.spacing_depth = 1.6, 4.0  # finer than the scan: exercises the up-zoom
    info.world_size_width_height, info.world_size_depth = 130.0, 170.0  # larger: exercises the padding

    shim = MICCAILoader.__new__(MICCAILoader)
    shim.SCAN_TO_COREGISTER_TO = ["x", scan, sitk.Cast(scan > 0, sitk.sitkUInt8)]
    shim.images_training_preprocessed_dir = str(tmp_path)
    MICCAILoader._prepare_coregistration_image(shim, info)
    old = sitk.ReadImage(os.path.join(tmp_path, COREGISTRATION_IMAGE_FILENAME + ".nii.gz"))

    new = template_grid(scan, info)
    assert new.GetSize() == old.GetSize()
    np.testing.assert_allclose(new.GetSpacing(), old.GetSpacing(), rtol=1e-6)
    np.testing.assert_allclose(new.GetOrigin(), old.GetOrigin(), atol=1e-3)
    np.testing.assert_allclose(new.GetDirection(), old.GetDirection(), atol=1e-6)
