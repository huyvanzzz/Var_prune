# HART-0.7B: Base vs FasterVAR

Side-by-side image and latency comparison. FasterVAR runs with the fixed settings from its authors' `sample_fastervar.py`.

## Run for real

1. On Kaggle, import `kaggle/hart_studio.ipynb`, choose accelerator **GPU T4 x2**, turn Internet **on** and choose Run All.
2. When `===== READY =====` appears, copy the Backend URL. Keep the cell running.
3. Open `frontend/index.html` in a browser, paste the URL and choose Connect.

Anyone with the URL can use the backend while the cell runs.

## Try the mock

```bash
python -m venv .venv
.venv/Scripts/python -m pip install -r requirements-dev.txt
HART_STUDIO_MOCK=1 .venv/Scripts/python -m uvicorn backend.server:app --factory --port 8000
.venv/Scripts/python -m http.server 3000 --directory frontend
```

Open http://localhost:3000 and connect to `http://localhost:8000`.

## Reading the numbers

- **AR** is the transformer loop only. **End to end** adds the text encoder, residual diffusion and VAE decode.
- Residual diffusion runs in FP32 in both branches. That is how the authors' FasterVAR code runs it; HART's own code uses FP16, so Base is raised to FP32 for a fair comparison. FasterVAR produced NaN with FP16 diffusion on a T4.
- Both branches use HART's PyTorch RMSNorm, because its CUDA kernel does not build on Kaggle.

## Tests

`.venv/Scripts/python -m pytest` (the browser tests use Microsoft Edge)
