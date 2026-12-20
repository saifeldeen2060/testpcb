import os
import re
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from ultralytics import YOLO


MODEL_PATH = Path(
    os.getenv(
        "MODEL_PATH",
        str(Path(__file__).resolve().parent.parent / "backend" / "models" / "best.pt"),
    )
)
IMGSZ = 640 
MAX_UPLOAD_BYTES = 10 * 1024 * 1024
ALLOWED_TYPES = {"image/jpeg", "image/png", "image/webp", "image/bmp"}

app = FastAPI(title="PCB Defect Inspector API", version="1.0.0")

allowed_origins = [
    origin.strip()
    for origin in os.getenv(
        "CORS_ORIGINS",
        "http://localhost:5173,http://127.0.0.1:5173",
    ).split(",")
    if origin.strip()
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


@lru_cache(maxsize=1)
def get_model() -> YOLO:
    if not MODEL_PATH.is_file():
        raise HTTPException(
            status_code=503,
            detail=f"Model checkpoint not found at {MODEL_PATH}.",
        )
    return YOLO(str(MODEL_PATH))


def normalize_class_name(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")


@app.get("/health")
def health() -> dict[str, str | list[str] | bool]:
    if not MODEL_PATH.is_file():
        return {"status": "model_missing", "checkpoint_found": False, "classes": []}
    model = get_model()
    return {
        "status": "ok",
        "checkpoint_found": True,
        "classes": list(model.names.values()),
    }


@app.post("/predict")
async def predict(
    file: UploadFile = File(...),
    conf: float = Form(0.25),
) -> dict[str, int | list[dict[str, str | float | list[float]]]]:
    if not 0 <= conf <= 1:
        raise HTTPException(status_code=422, detail="conf must be between 0 and 1.")
    if file.content_type not in ALLOWED_TYPES:
        raise HTTPException(
            status_code=415,
            detail="Upload a JPEG, PNG, WebP, or BMP image.",
        )

    raw = await file.read(MAX_UPLOAD_BYTES + 1)
    await file.close()
    if not raw:
        raise HTTPException(status_code=400, detail="The uploaded image is empty.")
    if len(raw) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="The image must be smaller than 10 MB.")

    image = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise HTTPException(status_code=400, detail="Could not read the file as an image.")

    height, width = image.shape[:2]
    # Training resized images to a square, so keep the same preprocessing here.
    resized = cv2.resize(image, (IMGSZ, IMGSZ))
    result = get_model().predict(
        source=resized,
        imgsz=IMGSZ,
        conf=conf,
        verbose=False,
    )[0]

    scale_x, scale_y = width / IMGSZ, height / IMGSZ
    detections: list[dict[str, str | float | list[float]]] = []
    if result.boxes is not None:
        for box in result.boxes:
            class_id = int(box.cls[0].item())
            class_names = result.names
            class_name = (
                class_names.get(class_id, str(class_id))
                if isinstance(class_names, dict)
                else class_names[class_id]
            )
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            detections.append(
                {
                    "class": normalize_class_name(str(class_name)),
                    "confidence": round(float(box.conf[0].item()), 4),
                    "box": [
                        round(x1 * scale_x),
                        round(y1 * scale_y),
                        round(x2 * scale_x),
                        round(y2 * scale_y),
                    ],
                }
            )

    detections.sort(key=lambda detection: -float(detection["confidence"]))
    return {"width": width, "height": height, "detections": detections}
