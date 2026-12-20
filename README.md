# PCB Defect Inspector

React/Vite frontend with a FastAPI backend for detecting PCB defects using an Ultralytics YOLO checkpoint.

## Model checkpoint

Place the trained weights at `backend/models/best.pt`. The backend also accepts a different checkpoint path through the `MODEL_PATH` environment variable. The checkpoint is not included in this repository.

The model's class names are returned as lowercase underscore-separated labels (for example, `missing_hole` and `spurious_copper`). The frontend has display names for those six defect classes and will also display other class names returned by the model.

## Run locally

1. Install frontend dependencies and start Vite from the project root:

   ```powershell
   npm install
   npm run dev
   ```

2. In a separate PowerShell terminal, install and start the API from the project root:

   ```powershell
   cd backend
   py -m venv .venv
   .\.venv\Scripts\python.exe -m pip install -r requirements.txt
   cd ..
   .\backend\.venv\Scripts\python.exe -m uvicorn src.app:app --reload --host 127.0.0.1 --port 8001
   ```

   If the checkpoint is elsewhere, set `MODEL_PATH` before starting Uvicorn:

   ```powershell
   $env:MODEL_PATH = "C:\path\to\best.pt"
   ```

Vite proxies `/api/predict` to the local backend on port `8001`. The frontend sends multipart image and confidence fields to that route. For a deployed frontend, set `VITE_API_URL` to the backend's base URL and configure the backend's `CORS_ORIGINS` environment variable with the deployed frontend origin(s).

## API

- `GET /health` reports whether the checkpoint is available and returns the model classes.
- `POST /predict` accepts multipart form fields `file` (JPEG, PNG, WebP, or BMP, up to 10 MB) and optional `conf` (0–1, default `0.25`).

The prediction response is `{ "detections": [{ "class": "missing_hole", "confidence": 0.94, "box": [x1, y1, x2, y2] }] }`.
