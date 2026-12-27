"""Local V3 API. Run from the project root with python -m uvicorn backend.main:app"""
from contextlib import asynccontextmanager, closing
import hashlib
from io import BytesIO
import json
import math
from pathlib import Path
import sqlite3
from threading import Lock
from time import perf_counter, time_ns

import numpy as np
import torch
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import RedirectResponse, Response
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageOps
from pydantic import BaseModel

from backend.face_detection import MODEL as DETECTOR_MODEL, detect_faces, load_detector
from scripts.model_v3 import load_model

MODEL_DIR = Path(__file__).resolve().parents[1] / "models" / "v3"
ROOT = Path(__file__).resolve().parents[1]
DB_PATH = ROOT / "data" / "gallery.sqlite3"


def connect_db():
    return sqlite3.connect(DB_PATH, timeout=30)


def initialize_gallery():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    with closing(connect_db()) as db, db:
        db.execute("""CREATE TABLE IF NOT EXISTS samples (
            id INTEGER PRIMARY KEY AUTOINCREMENT, name TEXT NOT NULL, embedding BLOB NOT NULL,
            photo BLOB NOT NULL, created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
        )""")


def read_profiles():
    # One snapshot per frame so enrollments and deletions work across workers.
    gallery = {}
    with closing(connect_db()) as db:
        for name, raw in db.execute("SELECT name, embedding FROM samples ORDER BY id"):
            vector = np.frombuffer(raw, dtype=np.float32).copy()
            if vector.size != app.state.config["embedding_size"]:
                raise RuntimeError("Gallery embedding size differs from the current model.")
            total, count = gallery.get(name, (np.zeros_like(vector), 0))
            gallery[name] = (total + vector, count + 1)
    return gallery


MAX_BYTES = 10 * 1024 * 1024
lock = Lock()


def load_calibration():
    path = MODEL_DIR / "live_calibration.json"
    if not path.exists():
        return {}
    data = json.loads(path.read_text(encoding="utf8"))
    if data.get("detector_sha256") != hashlib.sha256(DETECTOR_MODEL.read_bytes()).hexdigest():
        return {}
    if hashlib.sha256((MODEL_DIR / "model_v3.pth").read_bytes()).hexdigest() != data["model_sha256"]:
        return {}
    return {int(size): curve for size, curve in data["curves"].items()}


def match_confidence(distance, gallery_size, curves):
    """Estimate P(nearest identity correct) under the LFW reference mix."""
    if distance is None or not curves or not min(curves) <= gallery_size <= max(curves):
        return None
    sizes = sorted(curves)
    logits = [curves[n]["intercept"] + curves[n]["slope"] * distance for n in sizes]
    # Interpolate the fitted log odds between the two surrounding gallery sizes.
    score = np.interp(math.log(gallery_size), np.log(sizes), logits)
    return 1.0 / (1.0 + math.exp(-score))


@asynccontextmanager
async def lifespan(app):
    # Load one CPU model and one face detector for the whole session.
    state = app.state
    state.model, state.config = load_model(MODEL_DIR)
    state.calibration = load_calibration()
    state.detector = load_detector()
    initialize_gallery()
    yield


app = FastAPI(title="LFW Face Recognition", version="3.0", lifespan=lifespan)


@app.get("/", include_in_schema=False)
def home():
    return RedirectResponse("/app/")


@app.get("/health")
def health():
    cfg = app.state.config
    with closing(connect_db()) as db:
        size = db.execute("SELECT COUNT(DISTINCT name) FROM samples").fetchone()[0]
    return {
        "status": "ready",
        "model": cfg["architecture"],
        "face_detector": "YuNet",
        "device": "cpu",
        "embedding_size": cfg["embedding_size"],
        "identification_threshold": cfg["identification_threshold"],
        "confidence_max_gallery": max(app.state.calibration, default=0),
        "validation_accuracy": cfg.get("verification_accuracy"),
        "gallery_size": size,
        "photo_deletion": True,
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
    boxes = detect_faces(app.state.detector, image)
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
    """List enrolled people and their persisted photo references."""
    with lock, closing(connect_db()) as db:
        people = {}
        for ident, name, created in db.execute(
            "SELECT id, name, created_at FROM samples ORDER BY id DESC"
        ):
            person = people.setdefault(name, {"name": name, "samples": 0, "photos": []})
            person["samples"] += 1
            person["photos"].append({"id": ident, "created_at": created,
                                     "url": f"/gallery/photos/{ident}"})
        return list(people.values())


@app.get("/gallery/photos/{photo_id}")
def gallery_photo(photo_id: int):
    with closing(connect_db()) as db:
        row = db.execute("SELECT photo FROM samples WHERE id = ?", (photo_id,)).fetchone()
    if row is None:
        raise HTTPException(404, "Photo not found.")
    return Response(content=row[0], media_type="image/jpeg",
                    headers={"Cache-Control": "private, no-store"})


@app.delete("/gallery/photos/{photo_id}")
def delete_photo(photo_id: int):
    """Remove one sample and its embedding. The last sample removes the profile."""
    with lock, closing(connect_db()) as db, db:
        db.execute("BEGIN IMMEDIATE")
        row = db.execute("SELECT name FROM samples WHERE id = ?", (photo_id,)).fetchone()
        if row is None:
            raise HTTPException(404, "This photo has already been removed.")
        db.execute("DELETE FROM samples WHERE id = ?", (photo_id,))
        remaining = db.execute("SELECT COUNT(*) FROM samples WHERE name = ?", row).fetchone()[0]
    return {"id": photo_id, "samples": remaining}


class ProfileDeletion(BaseModel):
    name: str
    photo_ids: list[int]


@app.delete("/gallery/person")
def delete_person(profile: ProfileDeletion):
    """Delete exactly the set of photos shown when removal was confirmed."""
    with lock, closing(connect_db()) as db, db:
        db.execute("BEGIN IMMEDIATE")
        ids = [row[0] for row in db.execute(
            "SELECT id FROM samples WHERE name = ? ORDER BY id", (profile.name,)
        )]
        if not ids:
            raise HTTPException(404, "This profile no longer exists. Refresh the gallery.")
        if ids != sorted(profile.photo_ids):
            raise HTTPException(409, "The saved photos changed. Refresh the gallery and try again.")
        db.execute("DELETE FROM samples WHERE name = ?", (profile.name,))
    return {"deleted": len(ids), "samples": 0}


def prepare_sample(file):
    image = read_image(file)
    with lock:
        boxes, vectors = extract_faces(image)
    if len(boxes) != 1:
        raise HTTPException(422, f"{len(boxes)} faces detected. Choose a photo with just one face.")
    photo = BytesIO()
    image.thumbnail((1600, 1600))
    image.save(photo, format="JPEG", quality=90)
    return vectors[0].astype(np.float32).tobytes(), photo.getvalue()


def save_enrollment(name, files, *, numbered):
    name = name.strip()
    if not name or len(name) > 80 or name.casefold() == "unknown":
        raise HTTPException(422, "Use a name of 1 to 80 characters other than Unknown.")
    samples, errors = [], []
    for number, file in enumerate(files, start=1):
        try:
            samples.append(prepare_sample(file))
        except HTTPException as exc:
            if not numbered:
                raise
            errors.append({"number": number, "message": exc.detail})
    if errors:
        raise HTTPException(422, {"photos": errors})

    # Commit the entire selection together so replacing a failed photo cannot duplicate good ones.
    with lock, closing(connect_db()) as db, db:
        for embedding, photo in samples:
            # Existing galleries lack AUTOINCREMENT. Avoid recycling a deleted photo's URL.
            db.execute("""INSERT INTO samples (id, name, embedding, photo)
                          SELECT MAX(?, COALESCE(MAX(id), 0) + 1), ?, ?, ? FROM samples""",
                       (time_ns() // 1000, name, embedding, photo))
        count = db.execute("SELECT COUNT(*) FROM samples WHERE name = ?", (name,)).fetchone()[0]
        size = db.execute("SELECT COUNT(DISTINCT name) FROM samples").fetchone()[0]
    return {"name": name, "samples": count, "gallery_size": size}


@app.post("/enroll")
def enroll(name: str = Form(...), file: UploadFile = File(...)):
    """Upload one face. Reuse the same name for additional photos of that person."""
    return save_enrollment(name, [file], numbered=False)


@app.post("/enroll/batch")
def enroll_batch(name: str = Form(...), files: list[UploadFile] = File(...)):
    """Save all photos for one person or report the invalid one-based photo numbers."""
    return save_enrollment(name, files, numbered=True)


def match(vector, profiles):
    best_name, best_distance = "Unknown", None
    for name, (total, _) in profiles.items():
        centroid = total / max(float(np.linalg.norm(total)), 1e-12)
        distance = float(np.linalg.norm(vector - centroid))
        if best_distance is None or distance < best_distance:
            best_name, best_distance = name, distance

    if best_distance is None or best_distance > app.state.config["identification_threshold"]:
        best_name = "Unknown"
    return best_name, best_distance


@app.post("/image")
def recognize(file: UploadFile = File(...)):
    """Confidence estimates nearest-identity correctness, even for rejected candidates."""
    start = perf_counter()
    image = read_image(file)
    faces = []
    with lock:
        boxes, vectors = extract_faces(image)
        profiles = read_profiles()
        gallery_size = len(profiles)
        for box, vector in zip(boxes, vectors):
            x, y, w, h = map(int, box)
            name, distance = match(vector, profiles)
            faces.append({
                "box": {"x": x, "y": y, "width": w, "height": h},
                "name": name,
                "distance": distance,
                "confidence": match_confidence(distance, gallery_size, app.state.calibration)
            })
    return {
        "width": image.width, "height": image.height,
        "gallery_size": gallery_size,
        "identification_threshold": app.state.config["identification_threshold"],
        "faces": faces, "latency_ms": round((perf_counter() - start) * 1000, 2)
    }


app.mount("/app", StaticFiles(directory=ROOT / "frontend", html=True), name="frontend")
