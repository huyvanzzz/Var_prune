import contextlib

import pytest

from backend.runners.timing import StageTimer, cfg_schedule


def test_fastervar_schedule_matches_authors_script():
    # sample_fastervar.py: cfg = [cfg] * 14, then cfg[-2] = cfg[-1] = 0
    assert cfg_schedule(4.5, fastervar=True) == [4.5] * 12 + [0, 0]


def test_base_schedule_keeps_cfg_at_every_scale():
    assert cfg_schedule(4.5, fastervar=False) == [4.5] * 14


def test_ar_time_excludes_wrapped_stages():
    now = [0.0]

    class Part:
        def work(self, seconds):
            now[0] += seconds
            return "result"

    part = Part()
    timer = StageTimer(sync=lambda: None, clock=lambda: now[0])
    timer.wrap(part, "work", "vae")

    def whole():
        now[0] += 1.0
        return part.work(0.25)

    result, ms = timer.run(whole)
    assert result == "result"
    assert ms == {"vae": 250.0, "ar": 1000.0, "total": 1250.0}


# The tests below need torch: run them in the Python 3.10 model environment.

PRECISION = ["FP32"]


@contextlib.contextmanager
def fake_autocast(device, dtype=None, enabled=True):
    PRECISION.append(str(dtype) if enabled else "FP32")
    try:
        yield
    finally:
        PRECISION.pop()


class FakeHart:
    """Stands in for HARTForT2I: same call signature, tiny output, records its arguments."""

    def __init__(self, torch, value):
        self.torch, self.value, self.calls = torch, value, []
        self.diffusion_precision = []
        self.diffloss = type("Diff", (), {"sample": lambda _: self.diffusion_precision.append(PRECISION[-1])})()
        self.vae_proxy = (type("Vae", (), {"fhat_to_img": lambda self, img: img})(),)

    def _infer(self, **kwargs):
        self.calls.append(kwargs)
        self.diffloss.sample()
        return self.vae_proxy[0].fhat_to_img(self.torch.full((1, 3, 8, 8), self.value))

    def autoregressive_infer_cfg(self, **kwargs):
        return self._infer(name="base", **kwargs)

    def autoregressive_infer_cfg_fastervar(self, **kwargs):
        with self.torch.autocast("cuda", enabled=False):  # as the authors' code does around diffusion
            return self._infer(name="fastervar", **kwargs)


@pytest.fixture
def make_engine(monkeypatch):
    torch = pytest.importorskip("torch")
    from backend.runners.hart_engine import HartEngine

    monkeypatch.setattr(torch, "autocast", fake_autocast)
    monkeypatch.setattr(torch.cuda, "device", lambda i: contextlib.nullcontext())
    monkeypatch.setattr(torch.cuda, "synchronize", lambda i=None: None)
    monkeypatch.setattr(torch.Tensor, "to", lambda self, *a, **k: self)

    def make(base=0.25, fast=0.5):
        models = FakeHart(torch, base), FakeHart(torch, fast)
        ones = torch.ones(1, 300)
        return HartEngine(*models, encode=lambda prompt: (None, ones, ones, ones)), models

    return make


def test_each_branch_calls_its_own_upstream_method(make_engine):
    engine, (base, fast) = make_engine()
    result = engine.generate("a cup", seed=9, cfg_scale=3.0)
    b, f = base.calls[0], fast.calls[0]
    assert (b["name"], b["cfg"], b["g_seed"]) == ("base", [3.0] * 14, 9)
    assert (f["name"], f["cfg"], f["g_seed"], f["alpha"]) == ("fastervar", [3.0] * 12 + [0, 0], 9, "0.96")
    assert "alpha" not in b
    assert result.base.image.getpixel((0, 0)) == (63, 63, 63)
    assert result.fastervar.image.getpixel((0, 0)) == (127, 127, 127)
    assert 0 < result.base.ar_latency_ms < result.base.e2e_latency_ms


def test_nan_image_is_an_error_not_a_black_picture(make_engine):
    engine, _ = make_engine(fast=float("nan"))
    with pytest.raises(RuntimeError, match="FasterVAR.*NaN"):
        engine.generate("a cup", seed=1, cfg_scale=4.5)


def test_diffusion_runs_in_fp16_in_both_branches(make_engine):
    engine, (base, fast) = make_engine()
    engine.generate("a cup", seed=1, cfg_scale=4.5)
    assert base.diffusion_precision == fast.diffusion_precision == ["torch.float16"]


def test_precision_check_compares_fp16_with_authors_fp32_then_restores_fp16(make_engine):
    engine, (_, fast) = make_engine()
    assert engine.fp16_vs_fp32_psnr("a cup", seed=1) == 100.0  # the fake returns identical images
    assert set(fast.diffusion_precision) == {"torch.float16", "FP32"}
    engine.generate("a cup", seed=1, cfg_scale=4.5)
    assert fast.diffusion_precision[-1] == "torch.float16"
