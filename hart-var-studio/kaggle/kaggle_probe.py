"""Measures whether HART-0.7B Base and FasterVAR run on Kaggle GPU T4 x2 (FP16, SDPA).

In a Kaggle notebook with accelerator "GPU T4 x2" and Internet on, upload this file and run:
    !python kaggle_probe.py
Then send back everything after the line "===== PROBE REPORT =====".
"""
import json
import os
import subprocess
import sys
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(os.environ.get("HART_PROBE_ROOT", "/kaggle/working/hart_probe"))
DEPS, REPO = ROOT / "deps", ROOT / "FasterVAR"
WEIGHTS = Path(os.environ.get("HART_PROBE_WEIGHTS", "/tmp/hart_weights"))
FASTERVAR_COMMIT = "a85c8d66bebeffd60554f9a54fe88f8f60ed0e8f"
NUM_SCALES = 14
ALPHA = "0.96"  # hardcoded in the authors' sample_fastervar.py
PROMPT = "A ceramic teapot on a linen tablecloth by a sunlit window, 35mm film photo"
SEED, CFG, RUNS = 42, 4.5, 3


def cfg_schedule(cfg, fastervar):
    schedule = [cfg] * NUM_SCALES
    if fastervar:
        schedule[-2:] = [0, 0]
    return schedule


class StageTimer:
    """Splits one call into named inner stages; whatever is left is the AR loop."""

    def __init__(self, sync, clock=time.perf_counter):
        self.sync, self.clock, self.stages = sync, clock, {}

    def _timed(self, fn, *args, **kwargs):
        self.sync()
        start = self.clock()
        result = fn(*args, **kwargs)
        self.sync()
        return result, (self.clock() - start) * 1000

    def wrap(self, obj, method, name):
        original = getattr(obj, method)

        def wrapper(*args, **kwargs):
            result, ms = self._timed(original, *args, **kwargs)
            self.stages[name] = self.stages.get(name, 0.0) + ms
            return result

        setattr(obj, method, wrapper)

    def run(self, fn, *args, **kwargs):
        self.stages = {}
        result, total = self._timed(fn, *args, **kwargs)
        return result, {**self.stages, "ar": total - sum(self.stages.values()), "total": total}


# ---------------------------------------------------------------- setup

def sh(cmd, cwd=None, env=None):
    p = subprocess.run(cmd, cwd=cwd, env=env, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    return p.returncode, p.stdout


def must(cmd, **kw):
    code, out = sh(cmd, **kw)
    if code:
        raise RuntimeError(f"{' '.join(map(str, cmd))}\n{out[-3000:]}")


def fetch_repo_and_build():
    if not (REPO / "hart").exists():
        REPO.mkdir(parents=True, exist_ok=True)
        must(["git", "init", "-q"], cwd=REPO)
        must(["git", "fetch", "-q", "--depth", "1", "https://github.com/sen-mao/FasterVAR", FASTERVAR_COMMIT], cwd=REPO)
        must(["git", "checkout", "-q", "FETCH_HEAD"], cwd=REPO)
    # setup.py crashes when TORCH_CUDA_ARCH_LIST is set, and autodetects the GPU when it is not.
    env = {k: v for k, v in os.environ.items() if k != "TORCH_CUDA_ARCH_LIST"}
    code, out = sh(
        [sys.executable, "setup.py", "build_ext", "--build-lib", str(ROOT / "kernels")],
        cwd=REPO / "hart/hart/kernels", env=env,
    )
    (ROOT / "kernel_build.log").write_text(out)
    return {"ok": code == 0, "log_tail": "" if code == 0 else out[-2500:]}


def install_deps():
    # Separate folder: Kaggle's own packages stay untouched. Versions are HART's pins.
    must([sys.executable, "-m", "pip", "install", "-q", "--target", str(DEPS),
          "transformers==4.42.2", "numpy==1.26.4"])
    must([sys.executable, "-m", "pip", "install", "-q", "--no-deps", "--target", str(DEPS), "accelerate==0.27.2"])


def download_weights():
    from huggingface_hub import snapshot_download

    for name in ("hart-0.7b-1024px", "Qwen2-VL-1.5B-Instruct"):
        snapshot_download(f"mit-han-lab/{name}", local_dir=str(WEIGHTS / name))


def setup():
    ROOT.mkdir(parents=True, exist_ok=True)
    print("Setting up: dependencies, kernel build and about 11 GB of weights, in parallel...", flush=True)
    with ThreadPoolExecutor(3) as pool:
        build = pool.submit(fetch_repo_and_build)
        others = [pool.submit(install_deps), pool.submit(download_weights)]
        [f.result() for f in others]
        return build.result()


# ---------------------------------------------------------------- measurement

def use_pytorch_rmsnorm():
    """Only if the kernel build failed: same formula, from HART's own LlamaRMSNorm class."""
    import types

    pkg, kernels = types.ModuleType("hart_backend"), types.ModuleType("hart_backend.fused_kernels")
    pkg.fused_kernels = kernels
    sys.modules.update({"hart_backend": pkg, "hart_backend.fused_kernels": kernels})
    from hart.modules.networks import basic_hart

    basic_hart.LlamaRMSNormFused = basic_hart.LlamaRMSNorm


def load_hart(gpu):
    """Same steps as sample_fastervar.py, on the chosen GPU."""
    import torch
    from transformers import AutoModel

    path = WEIGHTS / "hart-0.7b-1024px/llm"
    with torch.cuda.device(gpu):  # upstream hardcodes .cuda(), which follows the current device
        model = AutoModel.from_pretrained(str(path), torch_dtype=torch.float16).to("cuda")
        model.diffloss = model.diffloss.float()
        model.eval()
        model.load_state_dict(torch.load(path / "ema_model.bin", map_location="cpu"))
    return model


def measure(report):
    import numpy as np
    import torch
    import transformers
    from PIL import Image

    report["env"] = {
        "python": sys.version.split()[0], "torch": torch.__version__, "cuda": torch.version.cuda,
        "transformers": transformers.__version__, "numpy": np.__version__,
        "gpus": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],
    }
    if torch.cuda.device_count() < 2:
        raise RuntimeError("Need 2 GPUs: choose accelerator 'GPU T4 x2'.")

    kernel_ok = report["kernel_build"]["ok"]
    if kernel_ok:
        try:
            import hart_backend.fused_kernels  # noqa: F401
        except Exception as exc:
            kernel_ok = False
            report["kernel_build"]["import_error"] = repr(exc)
    report["rmsnorm"] = "fused CUDA kernel" if kernel_ok else "PyTorch fallback"
    if not kernel_ok:
        use_pytorch_rmsnorm()

    from hart.modules.models.transformer import HARTForT2I  # noqa: F401  (registers the model)
    from hart.modules.networks import basic_hart
    from hart.utils import encode_prompts, llm_system_prompt
    from transformers import AutoModel, AutoTokenizer

    report["flash_attn_used"] = basic_hart.flash_attn_func is not None
    qwen = str(WEIGHTS / "Qwen2-VL-1.5B-Instruct")
    tokenizer = AutoTokenizer.from_pretrained(qwen)
    text_model = AutoModel.from_pretrained(qwen, torch_dtype=torch.float16).to("cuda:0").eval()
    models = {"base": (0, load_hart(0)), "fastervar": (1, load_hart(1))}
    gb = 1024**3
    report["vram_loaded_gb"] = [round(torch.cuda.memory_allocated(i) / gb, 2) for i in (0, 1)]

    def seed_all():
        np.random.seed(SEED)
        torch.manual_seed(SEED)

    images, reseed = {}, {"on": False}
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
        def encode():
            return encode_prompts([PROMPT], text_model, tokenizer, 300, llm_system_prompt, True)

        text_timer = StageTimer(sync=lambda: torch.cuda.synchronize(0))
        encode()
        (_, mask, positions, context), text_ms = text_timer.run(encode)
        report["text_encoder_ms"] = round(text_ms["total"], 1)
        report["text_finite"] = bool(torch.isfinite(context).all())

        for name, (gpu, model) in models.items():
            with torch.cuda.device(gpu):
                timer = StageTimer(sync=lambda gpu=gpu: torch.cuda.synchronize(gpu))
                sample = model.diffloss.sample

                def sample_maybe_reseeded(*a, _sample=sample, **k):
                    if reseed["on"]:
                        torch.manual_seed(SEED)
                    return _sample(*a, **k)

                model.diffloss.sample = sample_maybe_reseeded
                timer.wrap(model.diffloss, "sample", "diffusion")
                timer.wrap(model.vae_proxy[0], "fhat_to_img", "vae")
                fast = name == "fastervar"
                infer = model.autoregressive_infer_cfg_fastervar if fast else model.autoregressive_infer_cfg
                kwargs = dict(
                    B=1, label_B=context.to(gpu), cfg=cfg_schedule(CFG, fast), g_seed=SEED, more_smooth=True,
                    context_position_ids=positions.to(gpu), context_mask=mask.to(gpu),
                    **({"alpha": ALPHA} if fast else {}),
                )
                torch.cuda.reset_peak_memory_stats(gpu)
                runs = []
                for _ in range(RUNS + 1):  # the first run is warm-up
                    seed_all()
                    out, ms = timer.run(infer, **kwargs)
                    runs.append({k: round(v, 1) for k, v in ms.items()})
                images[name] = out.float().cpu()
                reseed["on"] = True
                seed_all()
                images[name + "_same_noise"] = infer(**kwargs).float().cpu()
                reseed["on"] = False
                img = images[name]
                report[name] = {
                    "gpu": gpu, "warmup_ms": runs[0], "runs_ms": runs[1:],
                    "peak_vram_gb": round(torch.cuda.max_memory_allocated(gpu) / gb, 2),
                    "shape": list(img.shape), "finite": bool(torch.isfinite(img).all()),
                    "mean": round(img.mean().item(), 4), "std": round(img.std().item(), 4),
                }
                print(name, json.dumps(report[name]), flush=True)

    def psnr(a, b):
        return round((-10 * torch.log10(((a - b) ** 2).mean().clamp_min(1e-12))).item(), 2)

    report["psnr_db"] = {
        "authors_rng": psnr(images["base"], images["fastervar"]),
        "same_diffusion_noise": psnr(images["base_same_noise"], images["fastervar_same_noise"]),
    }
    for name, img in images.items():
        arr = (img[0].clamp(0, 1) * 255).byte().permute(1, 2, 0).numpy()
        Image.fromarray(arr).save(ROOT / f"{name}.png")


def main():
    if "--measure" not in sys.argv:
        started = time.time()
        report = {"kernel_build": setup(), "setup_seconds": round(time.time() - started)}
        (ROOT / "report.json").write_text(json.dumps(report))
        paths = [DEPS, ROOT / "kernels", REPO / "hart"]
        env = {**os.environ, "PYTHONPATH": os.pathsep.join(map(str, paths))}
        sys.exit(subprocess.call([sys.executable, os.path.abspath(__file__), "--measure"], env=env))

    report = json.loads((ROOT / "report.json").read_text())
    try:
        measure(report)
    except Exception:
        report["error"] = traceback.format_exc()[-4000:]
    (ROOT / "report.json").write_text(json.dumps(report, indent=2))
    print("\n===== PROBE REPORT =====")
    print(json.dumps(report, indent=2))
    print(f"Images are in {ROOT}")


if __name__ == "__main__":
    main()
