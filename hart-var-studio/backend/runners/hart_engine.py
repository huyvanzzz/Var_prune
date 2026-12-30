"""Runs the authors' HART and FasterVAR code: Base on cuda:0, FasterVAR on cuda:1."""
import sys
import types
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from backend.runners.base_runner import Branch, Comparison, StudioEngine
from backend.runners.timing import StageTimer, cfg_schedule
from backend.schemas import GPUInfo

ALPHA = "0.96"  # hardcoded in the authors' sample_fastervar.py
MAX_TOKENS = 300
WARM_UP_PROMPT = "A ceramic teapot on a linen tablecloth by a sunlit window, 35mm film photo"
ROLES = ("Qwen2 text encoder + Base", "FasterVAR")


def _run_diffusion_in_fp32(diffloss):
    """Gives Base the precision the authors' FasterVAR loop already uses for this step.

    FP16 is not an option for both: FasterVAR produced NaN with it on a T4.
    """
    sample = diffloss.sample

    def sample_in_fp32(z, **kwargs):
        with torch.autocast("cuda", enabled=False):
            return sample(z=z.float(), **kwargs)

    diffloss.sample = sample_in_fp32


class HartEngine(StudioEngine):
    def __init__(self, base_model, fast_model, encode):
        self.encode = encode
        self.text_timer = StageTimer(sync=lambda: torch.cuda.synchronize(0))
        self.models = (base_model, fast_model)
        _run_diffusion_in_fp32(base_model.diffloss)
        self.timers = []
        for gpu, model in enumerate(self.models):
            timer = StageTimer(sync=lambda gpu=gpu: torch.cuda.synchronize(gpu))
            timer.wrap(model.diffloss, "sample", "diffusion")
            timer.wrap(model.vae_proxy[0], "fhat_to_img", "vae")
            self.timers.append(timer)

    def gpus(self):
        info = []
        for i, role in enumerate(ROLES):
            free, total = torch.cuda.mem_get_info(i)
            info.append(GPUInfo(
                index=i, name=torch.cuda.get_device_name(i), role=role,
                vram_used_gb=round((total - free) / 1024**3, 2), vram_total_gb=round(total / 1024**3, 2),
            ))
        return info

    def _branch(self, gpu, text, text_ms, seed, cfg_scale):
        _, mask, positions, context = text
        model, fast = self.models[gpu], gpu == 1
        infer = model.autoregressive_infer_cfg_fastervar if fast else model.autoregressive_infer_cfg
        extra = {"alpha": ALPHA} if fast else {}
        # Upstream hardcodes .cuda(), which follows the current device.
        with torch.cuda.device(gpu):
            inputs = [t.to(f"cuda:{gpu}") for t in (context, positions, mask)]
            np.random.seed(seed)
            torch.manual_seed(seed)
            out, ms = self.timers[gpu].run(
                infer, B=1, label_B=inputs[0], cfg=cfg_schedule(cfg_scale, fast), g_seed=seed,
                more_smooth=True, context_position_ids=inputs[1], context_mask=inputs[2], **extra,
            )
        if not torch.isfinite(out).all():
            raise RuntimeError(f"{'FasterVAR' if fast else 'Base'} produced NaN or infinite pixels")
        pixels = (out[0].float().clamp(0, 1) * 255).byte().permute(1, 2, 0).cpu().numpy()
        # Both branches need the text encoder, which runs once, so both totals include it.
        return Branch(Image.fromarray(pixels), ar_latency_ms=ms["ar"], e2e_latency_ms=text_ms + ms["total"])

    def generate(self, prompt, seed, cfg_scale):
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
            text, text_ms = self.text_timer.run(self.encode, prompt)
            # One after the other, so the branches do not compete for the CPU while timed.
            base, fast = (self._branch(g, text, text_ms["total"], seed, cfg_scale) for g in (0, 1))
        return Comparison(base=base, fastervar=fast)


def _use_pytorch_rmsnorm():
    """HART's CUDA kernel does not build on Kaggle (CUDA 13 vs PyTorch's 12.1).

    Both branches use HART's own PyTorch LlamaRMSNorm instead, which has the same formula.
    """
    package = types.ModuleType("hart_backend")
    package.fused_kernels = types.ModuleType("hart_backend.fused_kernels")
    sys.modules["hart_backend"] = package
    sys.modules["hart_backend.fused_kernels"] = package.fused_kernels
    from hart.modules.networks import basic_hart

    basic_hart.LlamaRMSNormFused = basic_hart.LlamaRMSNorm


def _load_hart(path: Path, gpu: int):
    """Same steps as sample_fastervar.py, on the chosen GPU."""
    from transformers import AutoModel

    with torch.cuda.device(gpu):
        model = AutoModel.from_pretrained(str(path), torch_dtype=torch.float16).to("cuda")
        model.diffloss = model.diffloss.float()
        model.eval()
        model.load_state_dict(torch.load(path / "ema_model.bin", map_location="cpu"))
    return model


def load_engine(weights: Path) -> HartEngine:
    if torch.cuda.device_count() < 2:
        raise RuntimeError("Need 2 GPUs: choose accelerator 'GPU T4 x2' on Kaggle.")
    _use_pytorch_rmsnorm()
    from hart.modules.models.transformer import HARTForT2I  # noqa: F401  (registers the model)
    from hart.utils import encode_prompts, llm_system_prompt
    from transformers import AutoModel, AutoTokenizer

    qwen = str(weights / "Qwen2-VL-1.5B-Instruct")
    tokenizer = AutoTokenizer.from_pretrained(qwen)
    text_model = AutoModel.from_pretrained(qwen, torch_dtype=torch.float16).to("cuda:0").eval()

    def encode(prompt):
        return encode_prompts([prompt], text_model, tokenizer, MAX_TOKENS, llm_system_prompt, True)

    hart = weights / "hart-0.7b-1024px" / "llm"
    engine = HartEngine(_load_hart(hart, 0), _load_hart(hart, 1), encode)
    engine.generate(WARM_UP_PROMPT, seed=42, cfg_scale=4.5)  # the first run is slower and would skew timings
    return engine
