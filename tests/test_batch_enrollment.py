"""Batch enrollment must report the failed positions without partial database writes."""
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from fastapi.testclient import TestClient
import numpy as np
from PIL import Image

from backend import main


class BatchEnrollment(TestCase):
    def test_replace_bad_photos_and_retry(self):
        stream = BytesIO()
        Image.new("RGB", (120, 120), "white").save(stream, "PNG")
        photo = ("files", ("sample.png", stream.getvalue(), "image/png"))
        broken = ("files", ("broken.png", b"invalid", "image/png"))
        single = ([[0, 0, 80, 80]], np.eye(1, 128, dtype=np.float32))
        multiple = (single[0] * 2, np.eye(2, 128, dtype=np.float32))
        with TemporaryDirectory() as tmp, patch.object(main, "DB_PATH", Path(tmp) / "test.db"):
            with TestClient(main.app) as client:
                def submit(files):
                    return client.post("/enroll/batch", data={"name": "Example"}, files=files)

                no_face = submit([photo])
                self.assertEqual(no_face.status_code, 422)
                self.assertIn("No face", no_face.json()["detail"]["photos"][0]["message"])
                with patch.object(main, "extract_faces", side_effect=[single, multiple, single]):
                    bad = submit([photo, broken, photo, photo])
                self.assertEqual(bad.status_code, 422)
                errors = bad.json()["detail"]["photos"]
                self.assertEqual([err["number"] for err in errors], [2, 3])
                self.assertIn("2 faces", errors[1]["message"])
                self.assertEqual(client.get("/gallery").json(), [])
                with patch.object(main, "extract_faces", return_value=single):
                    saved = submit([photo] * 4)
                    self.assertEqual(saved.status_code, 200)
                    self.assertEqual(saved.json()["samples"], 4)
                    self.assertEqual(submit([photo, broken]).status_code, 422)
            with TestClient(main.app) as client:
                profiles = client.get("/gallery").json()
                self.assertEqual(len(profiles), 1)
                self.assertEqual(len({p["id"] for p in profiles[0]["photos"]}), 4)
                self.assertEqual(profiles[0]["samples"], 4)
