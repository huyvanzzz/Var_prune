# HART-0.7B: Base vs FasterVAR

Side-by-side image and latency comparison. FasterVAR runs with the fixed settings from its authors' `sample_fastervar.py`.

**Status:** the API and page work in mock mode (synthetic images and timings). The real GPU engine is waiting for the Kaggle T4 measurements.

## Try the mock

```bash
python -m venv .venv
.venv/Scripts/python -m pip install -r requirements-dev.txt
HART_STUDIO_MOCK=1 .venv/Scripts/python -m uvicorn backend.server:app --factory --port 8000
.venv/Scripts/python -m http.server 3000 --directory frontend
```

Open http://localhost:3000 and connect to `http://localhost:8000`.

## Measure on Kaggle

1. On Kaggle, import `kaggle/hart_studio.ipynb`, choose accelerator **GPU T4 x2** and turn Internet **on**.
2. Choose Run All. The notebook pulls this repository and runs the probe.
3. Keep everything after `===== PROBE REPORT =====`.

## Tests

`.venv/Scripts/python -m pytest` (the browser tests use Microsoft Edge)
