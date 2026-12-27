"""Run with python -m unittest discover -s tests."""
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import numpy as np
from fastapi.testclient import TestClient
from PIL import Image

from backend import main


class LiveMetrics(TestCase):
    def test_curves(self):
        curves = main.load_calibration()
        self.assertTrue(curves)
        self.assertIsNone(main.match_confidence(None, 0, curves))
        self.assertIsNone(main.match_confidence(.4, 1, {}))
        self.assertIsNone(main.match_confidence(.4, max(curves) + 1, curves))
        for size in range(1, max(curves) + 1):
            high, low = [main.match_confidence(d, size, curves) for d in (.25, 1.4)]
            self.assertTrue(0 <= low < high <= 1)

    def test_api_scores_and_restart(self):
        image = BytesIO()
        Image.new("RGB", (100, 100)).save(image, format="JPEG")
        files = {"file": ("frame.jpg", image.getvalue(), "image/jpeg")}
        vectors = np.eye(2, 128, dtype=np.float32)
        first = ([[10, 10, 40, 40]], vectors[:1])
        both = ([[10, 10, 40, 40], [50, 50, 40, 40]], vectors)
        with TemporaryDirectory() as folder, patch.object(main, "DB_PATH", Path(folder)/"temp.sqlite3"):
            with TestClient(main.app) as client, patch.object(main, "extract_faces", return_value=first):
                empty = client.post("/image", files=files).json()["faces"][0]
                self.assertIsNone(empty["distance"])
                self.assertIsNone(empty["confidence"])
                response = client.post("/enroll", data={"name": "Sample"}, files=files)
                self.assertEqual(response.status_code, 200)
            with TestClient(main.app) as client, patch.object(main, "extract_faces", return_value=both):
                data = client.post("/image", files=files).json()
                self.assertEqual(data["identification_threshold"], client.get("/health").json()["identification_threshold"])
                self.assertEqual(data["gallery_size"], 1)
                accepted, rejected = data["faces"]
                self.assertEqual(accepted["name"], "Sample")
                self.assertEqual(rejected["name"], "Unknown")
                self.assertAlmostEqual(accepted["distance"], 0)
                self.assertAlmostEqual(rejected["distance"], 2**.5, places=6)
                self.assertGreater(accepted["confidence"], rejected["confidence"])
