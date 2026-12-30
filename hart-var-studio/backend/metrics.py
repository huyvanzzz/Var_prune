from typing import Dict, Optional

import numpy as np
from PIL import Image
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

_LPIPS_MODEL = None


def _lpips(base_np: np.ndarray, accel_np: np.ndarray, device: str) -> float:
    global _LPIPS_MODEL
    import lpips
    import torch

    if _LPIPS_MODEL is None:
        _LPIPS_MODEL = lpips.LPIPS(net="alex").to(device).eval()

    def tensor(arr):
        t = torch.from_numpy(arr.copy()).permute(2, 0, 1).unsqueeze(0)
        return t.float().to(device) / 127.5 - 1.0

    with torch.no_grad():
        return float(_LPIPS_MODEL(tensor(base_np), tensor(accel_np)).item())


def compute_image_metrics(
    base_img: Image.Image,
    accel_img: Image.Image,
    compute_lpips: bool = True,
    device: str = "cpu",
) -> Dict[str, Optional[float]]:
    base_np = np.asarray(base_img.convert("RGB"), dtype=np.uint8)
    accel_np = np.asarray(accel_img.convert("RGB"), dtype=np.uint8)

    if np.array_equal(base_np, accel_np):
        psnr, ssim = 100.0, 1.0  # PSNR is infinite here; JSON cannot carry inf
    else:
        psnr = float(peak_signal_noise_ratio(base_np, accel_np, data_range=255))
        ssim = float(structural_similarity(base_np, accel_np, channel_axis=2, data_range=255))

    return {
        "psnr_db": round(psnr, 2),
        "ssim": round(ssim, 4),
        "lpips": round(_lpips(base_np, accel_np, device), 4) if compute_lpips else None,
    }
