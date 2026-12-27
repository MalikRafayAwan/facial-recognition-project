"""Regression tests for background false positives in enrollment and live frames."""
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless
from unittest.mock import patch

import cv2
from fastapi.testclient import TestClient
import numpy as np
from PIL import Image

from backend import main
from backend.face_detection import detect_faces, load_detector


LFW = Path.home() / "scikit_learn_data/lfw_home/lfw_funneled/Aaron_Peirsol"
PORTRAIT = LFW / "Aaron_Peirsol_0001.jpg"


def background(seed=0):
    # This deterministic texture alone triggered multiple Haar detections.
    pixels = np.random.default_rng(seed).integers(0, 256, (90, 160), dtype=np.uint8)
    return Image.fromarray(cv2.resize(pixels, (1280, 720), interpolation=cv2.INTER_CUBIC))


def upload(image, fmt):
    stream = BytesIO()
    image.save(stream, fmt)
    return ("photo." + fmt.lower(), stream.getvalue(), "image/" + fmt.lower())


class FaceDetection(TestCase):
    def test_texture_is_not_a_face(self):
        detector = load_detector()
        for seed in range(10):
            with self.subTest(seed=seed):
                self.assertEqual(detect_faces(detector, background(seed).convert("RGB")), [])

    @skipUnless(PORTRAIT.exists(), "Requires the local LFW cache")
    def test_solo_and_group_photo_in_preview_and_save(self):
        frames = []
        with Image.open(PORTRAIT) as image:
            for seed in range(10):
                solo = background(seed)
                solo.paste(image, (515, 255))
                frames.append(("files", upload(solo, "JPEG")))
            group = solo.copy()
            group.paste(image.resize((150, 150)), (90, 170))
        frame, photo, pair = frames[0][1], upload(solo, "PNG"), upload(group, "JPEG")
        with TemporaryDirectory() as folder, patch.object(main, "DB_PATH", Path(folder) / "test.db"):
            with TestClient(main.app) as client:
                for file in (frame, photo):
                    faces = client.post("/image", files={"file": file}).json()["faces"]
                    self.assertEqual(len(faces), 1)
                    box = faces[0]["box"]
                    self.assertTrue(box["x"] < 640 < box["x"] + box["width"])
                    self.assertTrue(box["y"] < 380 < box["y"] + box["height"])
                data = {"name": "Example"}
                saved = client.post("/enroll", files={"file": photo}, data=data)
                self.assertEqual(saved.status_code, 200)
                saved = client.post("/enroll/batch", files=frames, data=data)
                self.assertEqual(saved.json()["samples"], 11)
                faces = client.post("/image", files={"file": pair}).json()["faces"]
                self.assertEqual(len(faces), 2)
                rejected = client.post("/enroll/batch", files=[("files", frame), ("files", pair)], data=data)
                self.assertEqual(rejected.status_code, 422)
                self.assertEqual(rejected.json()["detail"]["photos"][0]["number"], 2)
                self.assertEqual(client.get("/gallery").json()[0]["samples"], 11)
