from typing import List, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator


class GenerateRequest(BaseModel):
    # FasterVAR has no request parameters on purpose: it runs the authors' fixed config.
    model_config = ConfigDict(extra="forbid")

    prompt: str = Field(..., max_length=1000)
    seed: int = Field(default=42, ge=0, le=2**31 - 1)
    cfg_scale: float = Field(default=4.5, ge=1.0, le=10.0)

    @field_validator("prompt")
    @classmethod
    def prompt_not_blank(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("prompt must not be blank")
        return value


class BranchResult(BaseModel):
    image_b64: str
    ar_latency_ms: float
    e2e_latency_ms: float


class ComparisonMetrics(BaseModel):
    ar_speedup: float
    e2e_speedup: float
    psnr_db: float
    ssim: float
    lpips: Optional[float] = None


class GenerateResponse(BaseModel):
    seed: int
    prompt: str
    base: BranchResult
    fastervar: BranchResult
    metrics: ComparisonMetrics


class GPUInfo(BaseModel):
    index: int
    name: str
    role: str
    vram_used_gb: float
    vram_total_gb: float


class HealthResponse(BaseModel):
    status: str
    gpus: List[GPUInfo]
    mock_mode: bool
