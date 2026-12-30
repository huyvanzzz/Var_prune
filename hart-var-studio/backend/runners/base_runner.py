from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import List

import numpy as np
from PIL import Image, ImageFilter

from backend.schemas import GPUInfo


@dataclass
class Branch:
    image: Image.Image
    ar_latency_ms: float
    e2e_latency_ms: float


@dataclass
class Comparison:
    base: Branch
    fastervar: Branch


class StudioEngine(ABC):
    mock_mode = False
    compute_lpips = True

    @abstractmethod
    def gpus(self) -> List[GPUInfo]: ...

    @abstractmethod
    def generate(self, prompt: str, seed: int, cfg_scale: float) -> Comparison: ...


class MockStudioEngine(StudioEngine):
    """Synthetic pictures and invented latencies, for testing the API and UI without a GPU."""

    mock_mode = True
    compute_lpips = False

    def gpus(self) -> List[GPUInfo]:
        return []

    def generate(self, prompt: str, seed: int, cfg_scale: float) -> Comparison:
        rng = np.random.default_rng([seed, *prompt.encode("utf-8")])
        coarse = Image.fromarray(rng.integers(40, 220, (8, 8, 3), dtype=np.uint8))
        smooth = np.asarray(coarse.resize((1024, 1024), Image.Resampling.BICUBIC), dtype=np.int16)
        grain = rng.integers(-12, 13, (1024, 1024, 1), dtype=np.int16)
        base = Image.fromarray(np.clip(smooth + grain, 0, 255).astype(np.uint8))
        return Comparison(
            base=Branch(base, ar_latency_ms=1000.0, e2e_latency_ms=1400.0),
            fastervar=Branch(
                base.filter(ImageFilter.GaussianBlur(1.5)),
                ar_latency_ms=625.0,
                e2e_latency_ms=1025.0,
            ),
        )
