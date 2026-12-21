"""Local V3 API. Run from the project root with python -m uvicorn backend.main:app"""
from contextlib import asynccontextmanager
from io import BytesIO
from pathlib import Path
from threading import Lock
from time import perf_counter

import cv2
import numpy as np
import torch
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import RedirectResponse
from PIL import Image, ImageOps

from scripts.model_v3 import load_model

MODEL_DIR = Path(__file__).resolve().parents[1] / "models" / "v3"
MAX_BYTES = 10 * 1024 * 1024
lock = Lock()


@asynccontextmanager
async def lifespan(app):
    # Load one CPU model and one face detector for the whole session.
    state = app.state
    state.model, state.config = load_model(MODEL_DIR)
    cascade = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
    state.detector = cv2.CascadeClassifier(str(cascade))
    if state.detector.empty():
        raise RuntimeError("OpenCV could not load the frontal face detector.")
    state.gallery = {}
    yield
    state.gallery.clear()


app = FastAPI(title="LFW Face Recognition", version="3.0", lifespan=lifespan)


@app.get("/", include_in_schema=False)
def home():
    return RedirectResponse("/docs")


@app.get("/health")
def health():
    cfg = app.state.config
    return {
        "status": "ready",
        "model": cfg["architecture"],
        "device": "cpu",
        "embedding_size": cfg["embedding_size"],
        "identification_threshold": cfg["identification_threshold"],
        "gallery_size": len(app.state.gallery)
    }


def read_image(file):
    data = file.file.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise HTTPException(413, "Choose an image under 10 MB.")
    try:
        with Image.open(BytesIO(data)) as image:
            if image.width * image.height > 20_000_000:
                raise HTTPException(413, "Choose an image under 20 megapixels.")
            return ImageOps.exif_transpose(image).convert("RGB")
    except (OSError, ValueError, Image.DecompressionBombError):
        raise HTTPException(400, "Upload a readable image, for example a JPG or PNG.")


def extract_faces(image):
    gray = cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2GRAY)
    boxes = app.state.detector.detectMultiScale(
        gray, scaleFactor=1.1, minNeighbors=5, minSize=(40, 40)
    )
    if len(boxes) == 0:
        raise HTTPException(422, "No face found. Try a well-lit, front-facing photo.")
    if len(boxes) > 32:
        raise HTTPException(422, "Use a photo with at most 32 faces.")

    cfg = app.state.config
    size = (cfg["image_width"], cfg["image_height"])
    crops = []
    for x, y, w, h in boxes:
        # Centre the crop at the training aspect ratio, without stretching the face.
        cx, cy = x + w / 2, y + h / 2
        crop_h = min(h * 1.08, image.height, image.width * size[1] / size[0])
        crop_w = crop_h * size[0] / size[1]
        left = max(0, min(cx - crop_w / 2, image.width - crop_w))
        top = max(0, min(cy - crop_h / 2, image.height - crop_h))
        face = image.crop((left, top, left + crop_w, top + crop_h))
        face = face.resize(size, Image.Resampling.BILINEAR)
        crops.append(np.asarray(face, dtype=np.float32) / 255.0)

    batch = torch.from_numpy(np.stack(crops)).permute(0, 3, 1, 2)
    with torch.inference_mode():
        vectors = app.state.model(batch).cpu().numpy()
    return boxes, vectors


@app.get("/gallery")
def gallery():
    """List enrolled names. Restarting the server clears the gallery."""
    with lock:
        return [{"name": name, "samples": count}
                for name, (_, count) in app.state.gallery.items()]


@app.post("/enroll")
def enroll(name: str = Form(...), file: UploadFile = File(...)):
    """Upload one face. Reuse the same name for additional photos of that person."""
    name = name.strip()
    if not name or len(name) > 80 or name.casefold() == "unknown":
        raise HTTPException(422, "Use a name of 1 to 80 characters other than Unknown.")
    image = read_image(file)
    with lock:
        boxes, vectors = extract_faces(image)
        if len(boxes) != 1:
            raise HTTPException(422, "Enrolment requires exactly one face.")
        total, count = app.state.gallery.get(name, (np.zeros_like(vectors[0]), 0))
        app.state.gallery[name] = (total + vectors[0], count + 1)
        return {"name": name, "samples": count + 1, "gallery_size": len(app.state.gallery)}


def match(vector):
    best_name, best_distance = "Unknown", None
    for name, (total, _) in app.state.gallery.items():
        centroid = total / max(float(np.linalg.norm(total)), 1e-12)
        distance = float(np.linalg.norm(vector - centroid))
        if best_distance is None or distance < best_distance:
            best_name, best_distance = name, distance

    if best_distance is None or best_distance > app.state.config["identification_threshold"]:
        best_name = "Unknown"
    return best_name, best_distance


@app.post("/image")
def recognize(file: UploadFile = File(...)):
    """Return face boxes, nearest distances and names for a photo."""
    start = perf_counter()
    image = read_image(file)
    faces = []
    with lock:
        boxes, vectors = extract_faces(image)
        for box, vector in zip(boxes, vectors):
            x, y, w, h = map(int, box)
            name, distance = match(vector)
            faces.append({
                "box": {"x": x, "y": y, "width": w, "height": h},
                "name": name,
                "distance": distance
            })
    return {
        "width": image.width, "height": image.height,
        "faces": faces, "latency_ms": round((perf_counter() - start) * 1000, 2)
    }
