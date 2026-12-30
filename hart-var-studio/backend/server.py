import asyncio
import base64
import io
import logging
import os
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware

from backend.metrics import compute_image_metrics
from backend.runners.base_runner import Branch, MockStudioEngine, StudioEngine
from backend.schemas import (
    BranchResult,
    ComparisonMetrics,
    GenerateRequest,
    GenerateResponse,
    HealthResponse,
)

log = logging.getLogger("hart_studio")


def _branch_result(branch: Branch) -> BranchResult:
    buf = io.BytesIO()
    branch.image.save(buf, format="PNG", compress_level=1)
    return BranchResult(
        image_b64="data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii"),
        ar_latency_ms=round(branch.ar_latency_ms, 1),
        e2e_latency_ms=round(branch.e2e_latency_ms, 1),
    )


def _run(engine: StudioEngine, req: GenerateRequest) -> GenerateResponse:
    result = engine.generate(req.prompt, req.seed, req.cfg_scale)
    base, fast = result.base, result.fastervar
    return GenerateResponse(
        seed=req.seed,
        prompt=req.prompt,
        base=_branch_result(base),
        fastervar=_branch_result(fast),
        metrics=ComparisonMetrics(
            ar_speedup=round(base.ar_latency_ms / fast.ar_latency_ms, 2),
            e2e_speedup=round(base.e2e_latency_ms / fast.e2e_latency_ms, 2),
            **compute_image_metrics(base.image, fast.image, compute_lpips=engine.compute_lpips),
        ),
    )


def create_app(engine: StudioEngine) -> FastAPI:
    app = FastAPI(title="HART-0.7B: Base vs FasterVAR")
    app.add_middleware(
        CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"]
    )
    gpu_lock = asyncio.Lock()  # one generation at a time: no OOM, no skewed timings

    @app.get("/api/health", response_model=HealthResponse)
    def health():
        return HealthResponse(status="ready", gpus=engine.gpus(), mock_mode=engine.mock_mode)

    @app.post("/api/generate", response_model=GenerateResponse)
    async def generate(req: GenerateRequest):
        async with gpu_lock:
            try:
                return await run_in_threadpool(_run, engine, req)
            except Exception as exc:
                log.exception("generation failed")
                raise HTTPException(500, f"{type(exc).__name__}: {exc}") from exc

    return app


def app() -> FastAPI:
    """Factory for `uvicorn backend.server:app --factory`."""
    if os.environ.get("HART_STUDIO_MOCK") == "1":
        return create_app(MockStudioEngine())
    from backend.runners.hart_engine import load_engine  # needs torch, HART and two GPUs

    return create_app(load_engine(Path(os.environ["HART_WEIGHTS"])))
