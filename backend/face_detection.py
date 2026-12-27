"""Shared face detection for photos, camera frames, and calibration."""
from pathlib import Path

import cv2
import numpy as np


MODEL = Path(__file__).resolve().parents[1] / "models" / "face_detection_yunet_2023mar.onnx"


def load_detector():
    # YuNet filters low-score candidates and suppresses overlapping boxes before counting.
    return cv2.FaceDetectorYN.create(str(MODEL), "", (320, 320),
                                     score_threshold=0.82, nms_threshold=0.3)


def detect_faces(detector, image):
    # Keep large close-ups within the detector's scale range. Use the original
    # image for embeddings, so downsampling the search does not blur the crops.
    width, height = image.size
    scale = min(1.0, 640 / max(width, height), 400 / min(width, height))
    size = max(1, round(width * scale)), max(1, round(height * scale))
    if min(size) < 24:
        return []
    frame = np.asarray(image)
    if size != image.size:
        frame = cv2.resize(frame, size, interpolation=cv2.INTER_AREA)
    detector.setInputSize(size)
    _, faces = detector.detect(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
    if faces is None:
        return []

    # Keep distinct faces, including smaller ones beside a foreground subject.
    boxes = []
    sx, sy = width / size[0], height / size[1]
    for x, y, w, h in faces[:, :4].tolist():
        left, top = max(0, round(x * sx)), max(0, round(y * sy))
        right = min(width, round((x + w) * sx))
        bottom = min(height, round((y + h) * sy))
        if min(right - left, bottom - top) >= 24:
            boxes.append((left, top, right - left, bottom - top))
    return boxes
