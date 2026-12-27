"""Fit nearest-identity confidence on validation people, then evaluate on test people.
Run from the project root with python -m scripts.calibrate_live.
Uses an existing local LFW cache only. No gallery or webcam data is accessed.
"""
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from fastapi import HTTPException
from PIL import Image
from sklearn.linear_model import LogisticRegression

from backend import main
from backend.face_detection import MODEL as DETECTOR_MODEL, load_detector

SIZES = (1, 2, 4, 8, 16, 32, 64, 128)


def collect(folders, ids):
    people = []
    for person in ids:
        vectors = []
        for path in sorted(folders[person].glob("*.jpg")):
            with Image.open(path) as photo:
                try:
                    boxes, embeddings = main.extract_faces(photo.convert("RGB"))
                except HTTPException as exc:
                    if exc.status_code == 422:
                        continue
                    raise
            if len(boxes) == 1:
                vectors.append(embeddings[0])
        if len(vectors) >= 2:
            people.append(np.stack(vectors))
    print("Usable identities", len(people), "photos", sum(map(len, people)), flush=True)
    return people


def trials(people, seed):
    # Each query is scored once with its identity enrolled and once without it.
    # Average over enrollment draws. Each identity receives equal weight.
    rng = np.random.default_rng(seed)
    n = len(people)
    if n <= max(SIZES):
        raise ValueError("Not enough valid identities for calibration.")
    samples = {size: [] for size in SIZES}
    for _ in range(40):
        queries, gallery = [], []
        for images in people:
            indices = rng.permutation(len(images))
            queries.append(images[indices[0]])
            center = images[indices[1:4]].mean(axis=0)
            gallery.append(center / max(np.linalg.norm(center), 1e-12))
        distances = np.linalg.norm(np.array(queries)[:, None, :] - np.array(gallery), axis=2)
        own = distances.diagonal().copy()
        np.fill_diagonal(distances, np.inf)
        # Random subsets of distractors, excluding the query identity.
        order = (rng.random((n, n)) + np.eye(n)).argsort(axis=1)
        nearest = np.minimum.accumulate(np.take_along_axis(distances, order, axis=1), axis=1)
        for size in SIZES:
            other = nearest[:, size-2] if size > 1 else np.full(n, np.inf)
            samples[size].append(np.column_stack((
                np.r_[np.minimum(own, other), nearest[:, size-1]],
                np.r_[own < other, np.zeros(n)])))
    return {size: np.vstack(rows).T for size, rows in samples.items()}


def main_calibration():
    torch.set_num_threads(2)
    cv2.setNumThreads(2)
    root = Path.home() / "scikit_learn_data/lfw_home/lfw_funneled"
    folders = sorted((p for p in root.iterdir() if p.is_dir()), key=lambda p: p.name.replace("_", " "))
    if len(folders) != 5749:
        raise ValueError("Expected the full LFW dataset in the local scikit-learn cache.")
    cfg_dir = main.MODEL_DIR
    state = main.app.state
    state.model, state.config = main.load_model(cfg_dir)
    state.detector = load_detector()
    with np.load(cfg_dir / "dataset_split.npz") as split:
        train, val, test = (split[key] for key in ("train_ids", "val_ids", "test_ids"))
        if len(np.unique(np.r_[train, val, test])) != len(train) + len(val) + len(test):
            raise ValueError("Identity splits overlap.")
        val_people = collect(folders, val)
        validation = trials(val_people, 72)
        models = {}
        for size, (d, y) in validation.items():
            fit = LogisticRegression(C=100).fit(d[:, None], y)
            models[size] = {"slope": float(fit.coef_[0, 0]), "intercept": float(fit.intercept_[0])}
        test_people = collect(folders, test)
        testing = trials(test_people, 73)

    report = {}
    for size, (d, y) in testing.items():
        score = d * models[size]["slope"] + models[size]["intercept"]
        pred = 1 / (1 + np.exp(-score))
        bins = np.minimum((pred * 10).astype(int), 9)
        ece = sum(abs((pred[bins == b] - y[bins == b]).sum()) for b in range(10)) / len(y)
        report[size] = dict(brier=float(np.mean((pred-y)**2)), ece=float(ece),
                            constant_brier=float(np.mean((validation[size][1].mean()-y)**2)))
        print(size, report[size], flush=True)
    payload = {
        "detector_sha256": hashlib.sha256(DETECTOR_MODEL.read_bytes()).hexdigest(),
        "model_sha256": hashlib.sha256((cfg_dir / "model_v3.pth").read_bytes()).hexdigest(),
        "validation_identities": len(val_people), "test_identities": len(test_people),
        "known_fraction": 0.5, "curves": models, "test_metrics": report
    }
    (cfg_dir / "live_calibration.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    main_calibration()
