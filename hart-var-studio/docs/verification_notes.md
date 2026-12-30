# Task 1: Upstream verification notes

Checked 2026-12-30. **Gate result: STOP.** U1 fails; U2, U3 and U5 diverge from the plan; U4 is unmeasured.
No integration code has been written.

| Repo | Commit inspected |
| :-- | :-- |
| mit-han-lab/hart | `e28a41fe15025baf3d48ab004f5d3727c88d8fc7` |
| sen-mao/FasterVAR | `a85c8d66bebeffd60554f9a54fe88f8f60ed0e8f` |
| STOVAGtz/DepthVAR | none: repository has zero commits and zero refs |

Evidence labels: **[code]** read in source, **[run]** executed locally, **[paper]** stated in the paper, **[unmeasured]** needs a Kaggle T4.

## U1: DepthVAR HART support: FAIL
- [run] `git ls-remote` returns nothing. GitHub API: size 0, 0 forks, created and last pushed 2026-03-16T09:01:06Z.
- No `budget_r`, `schedule` or `use_cyclic_rotation` interface exists to verify. The names in plan Section 2 have no upstream source.

What the paper (arXiv 2604.17286v1) does specify for HART:
- R is a **reference scale index**, not a continuous budget. HART uses R in {9, 10}; scales with index > R are accelerated.
- Mean depth at scale i > R is `h_R*w_R / (h_i*w_i)`. With HART patch_nums: R=9 gives 0.605 / 0.340 / 0.191 / 0.108 for 27/36/48/64; R=10 gives 0.562 / 0.316 / 0.178 for 36/48/64.
- Metric MAE, reference layers 8 to 17, sigmoid k=12, eta=0.8, similarity threshold 0.9 with window 5.
- Reported on RTX 3090, VAE excluded: baseline 1102 ms, R=9 710 ms (1.55x), R=10 856 ms (1.29x).

What the paper leaves open, so a reimplementation must choose:
- Bit-reversal uses k = log2 L, but HART has L = 24, which is not a power of two.
- How depth-based code blending interacts with HART's final residual-diffusion stage.
- Exact similarity-restoration procedure (deferred to SparseVAR).

## U2: FasterVAR HART support: PRESENT, parameters differ
- [code] Entry: `FasterVAR/hart/sample_fastervar.py`; method `HARTForT2I.autoregressive_infer_cfg_fastervar(..., cfg: list, alpha: str)`.
- [code] Uses the standard `mit-han-lab/hart-0.7b-1024px/llm` checkpoint.
- [code] `skip_start_scale` does not exist. CFG skipping is a 14-entry `cfg` list with 0 at skipped scales. Upstream zeroes only `[-2, -1]`, i.e. 0-based index 12 (48 and 64). The plan's default of 10 would skip four scales.
- [code] The skipped scales must be a contiguous suffix including the last scale: the KV cache is cut to the unconditional half and not restored, and the scale-64 position indices only match the sampled tokens when its cfg is 0.
- [code] `low_rank_ratio` does not exist. The control is `alpha`, a string key into per-layer rank presets, applied only at scale 64.
- [run] **The 14 alpha presets are practically identical**: mean ratio 0.2737 to 0.2755 from alpha 0.70 to 0.999 (mean rank 421 to 423). A slider over alpha would change essentially nothing.
- [code] The fork's baseline `autoregressive_infer_cfg` also indexes `cfg[si]`, so it needs a list, not a float.
- [code] The fork and original HART share the package name `hart`; only one can be imported per process. Apart from the cfg list and device handling, the fork's baseline loop is unchanged, so the fork can serve both branches.

## U3: Kernels and attention on T4: DIVERGES
- [code] `flash_attn` imports are guarded; without it, attention falls through to PyTorch `scaled_dot_product_attention` with the same scale. PASS.
- [code] `basic_hart.py:10` imports `hart_backend.fused_kernels` unconditionally. In the active inference path the kernel is used by `LlamaRMSNormFused`; the fused-RoPE calls in `LlamaAttention` are commented out. A pure-PyTorch `LlamaRMSNorm` exists in the same file but is not selectable by config.
- [run] **`TORCH_CUDA_ARCH_LIST="7.5"` crashes the build**: `setup.py:123` does `compute_capabilities[0]` on a `set` (`TypeError: 'set' object is not subscriptable`). Leaving the variable unset avoids that branch and autodetects the GPU.
- [unmeasured] Actual compilation on Kaggle. No nvcc or T4 is available locally.
- [code] `pyproject.toml` pins torch 2.3.0 / transformers 4.42.2 / numpy 1.26.4 for Python 3.10; compatibility with the current Kaggle image must be checked there.

## U4: FP16 and VRAM: UNMEASURED
- [code] FP16 is an upstream path: `app.py` and `sample_fastervar.py` load HART and Qwen in float16 under FP16 autocast. `sample_fastervar.py` keeps `model.diffloss` in float32.
- [run] Checkpoint sizes: HART 3.31 GB (float32, about 1.65 GB in FP16), Qwen2 4.42 GB (bfloat16, about the same in FP16; the plan assumed about 3 GB). NaN behaviour and peak VRAM need a T4.

## U5: Heatmap extraction: NOT AVAILABLE
- No upstream code, so no extraction point. A reimplementation would own the depth score map directly.
- [paper] "Scales 9-12" in the paper's Figure 7 cannot be HART's final four: HART has 14 scales (index 0 to 13). HART's dynamic scales are 10 to 13 for R=9 and 11 to 13 for R=10.

## Other findings affecting Task 4
- [code] The model code hardcodes `.cuda()` and `torch.device("cuda")`, which target the current device (cuda:0 by default). The cuda:1 branch needs its own current-device context or its own process.
- [code] AR loop, residual diffusion and VAE decode all happen inside one method, so `ar_latency_ms` needs timers around `diffloss.sample` and `fhat_to_img`.
- [code] FasterVAR's random projection and index sampling draw from the global RNG before diffusion noise is drawn. With the same seed, Base and FasterVAR therefore get different diffusion noise, which affects PSNR/SSIM/LPIPS unless the RNG is reseeded before diffusion.

## Decisions (2026-12-30)
- DepthVAR is dropped. The comparison is Base vs FasterVAR only.
- FasterVAR runs exactly as hardcoded in the authors' `sample_fastervar.py`: cfg 0 at the last two scales, alpha '0.96'. The API and page expose no FasterVAR parameters.
- `kaggle/kaggle_probe.py` measures U3 and U4 on T4 x2 before the real engine (Task 4) is written.

## Kaggle finding (first probe run)
- Kaggle runs Python 3.13. HART's pins (`torch 2.3.0`, `transformers 4.42.2` with `tokenizers<0.20`) have no 3.13 builds, so the install fails.
- [run] The same pins resolve to binary wheels for Linux on Python 3.10, the version in HART's README. The probe therefore creates its own Python 3.10 environment with `uv`.

## T4 x2 measurements (second probe run, 1024x1024, median of 3 after warm-up)

| | Base (cuda:0) | FasterVAR (cuda:1) | Speedup |
| :-- | --: | --: | --: |
| AR loop | 3370 ms | 1518 ms | 2.22x |
| Residual diffusion | 340 ms | 1297 ms | 0.26x |
| VAE decode | 754 ms | 744 ms | same |
| Total without text encoder (83 ms) | 4458 ms | 3559 ms | 1.25x |
| Peak VRAM | 8.31 GB | 4.68 GB | |

- **U4 PASS:** FP16 output is finite and VRAM is well below 14.5 GB.
- **U3 resolved with the fallback:** the CUDA kernel does not build (Kaggle CUDA 13.0, PyTorch CUDA 12.1). Both branches use HART's PyTorch `LlamaRMSNorm`; attention uses SDPA.
- [code] The diffusion gap comes from upstream: the FasterVAR loop disables autocast and calls `diffloss` on `.float()` input (FP32), while the baseline loop stays under FP16 autocast. Kept as the authors wrote it.
- PSNR Base vs FasterVAR was 23.24 dB with the authors' RNG use and 23.97 dB with identical diffusion noise. The small gap does not justify changing upstream, so the RNG is left alone.
- The probe script is removed; `kaggle/kaggle_launch.py` reuses its setup.

## Decision: FP16 diffusion in both branches (2026-12-30)
- Supersedes "kept as the authors wrote it" for diffusion precision only.
- [paper] FasterVAR reports no HART result, and never mentions precision. The closest case is STAR (alpha 0.96 at scale 64, no skipped scales): 1.74x.
- Expected from the stage timings, not yet measured: FasterVAR about 2600 ms, about 1.7x over Base.
- Image quality with FP16 diffusion is checked at server startup against the FP32 image (same prompt and seed).

## Decision: FP32 diffusion in both branches (2026-12-31)
- Supersedes the FP16 decision. In the first Kaggle run with FP16 diffusion, FasterVAR produced NaN at warm-up while Base was fine, so the server stopped. The prompt and seed also differed from the earlier FP32 runs, so precision is the likely cause, not a proven one.
- FasterVAR is back to the authors' code. Base diffusion is raised from FP16 to FP32.
- Expected from the stage timings, not yet measured: Base about 5400 ms, about 1.5x speedup.
