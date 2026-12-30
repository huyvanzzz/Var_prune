import numpy as np
from PIL import Image

from backend.metrics import compute_image_metrics


def _flat(value):
    return Image.fromarray(np.full((64, 64, 3), value, dtype=np.uint8))


def test_identical_images_perfect_metrics():
    res = compute_image_metrics(_flat(128), _flat(128), compute_lpips=False)
    assert res["psnr_db"] >= 99.0
    assert abs(res["ssim"] - 1.0) < 1e-4


def test_different_images_match_psnr_formula():
    res = compute_image_metrics(_flat(0), _flat(128), compute_lpips=False)
    assert res["psnr_db"] == round(20 * np.log10(255 / 128), 2)
    assert 0.0 <= res["ssim"] < 1.0


def test_lpips_is_none_when_not_computed():
    assert compute_image_metrics(_flat(0), _flat(9), compute_lpips=False)["lpips"] is None
