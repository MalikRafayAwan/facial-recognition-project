"""Photo deletion never touches the user's gallery."""
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import numpy as np
from fastapi.testclient import TestClient
from PIL import Image

from backend import main


class PhotoDeletion(TestCase):
    def test_remove_only_the_confirmed_person(self):
        with TemporaryDirectory() as folder, patch.object(main, "DB_PATH", Path(folder) / "test.db"):
            with TestClient(main.app) as client:
                with main.closing(main.connect_db()) as db, db:
                    db.executemany("INSERT INTO samples (name, embedding, photo) VALUES (?, ?, ?)",
                                   [(name, vec.tobytes(), b"sample")
                                    for name, vec in zip(["A", "a", "A"], np.eye(3, 128, dtype=np.float32))])
                def remove(ids):
                    return client.request("DELETE", "/gallery/person", json={"name": "A", "photo_ids": ids})

                first, other = client.get("/gallery").json()
                ids = [photo["id"] for photo in first["photos"]]
                self.assertEqual(remove(ids[:1]).status_code, 409)
                self.assertEqual(remove(ids + [other["photos"][0]["id"]]).status_code, 409)
                self.assertEqual(client.get("/gallery").json(), [first, other])
                self.assertEqual(remove(ids).json()["deleted"], 2)
                self.assertEqual(remove(ids).status_code, 404)
                self.assertEqual(list(main.read_profiles()), ["a"])
                for photo in first["photos"]:
                    self.assertEqual(client.get(photo["url"]).status_code, 404)
            with TestClient(main.app) as client:
                self.assertEqual(client.get("/gallery").json(), [other])

    def test_delete_rebuilds_profile_and_survives_restart(self):
        stream = BytesIO()
        Image.new("RGB", (100, 100)).save(stream, format="JPEG")
        files = {"file": ("frame.jpg", stream.getvalue(), "image/jpeg")}
        vectors = np.eye(3, 128, dtype=np.float32)
        with TemporaryDirectory() as folder, patch.object(main, "DB_PATH", Path(folder) / "gallery.sqlite3"):
            # Check compatibility with pre-delete databases.
            with main.closing(main.connect_db()) as db, db:
                db.execute("""CREATE TABLE samples (id INTEGER PRIMARY KEY, name TEXT NOT NULL,
                    embedding BLOB NOT NULL, photo BLOB NOT NULL,
                    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP)""")
                db.execute("INSERT INTO samples VALUES (1, ?, ?, ?, CURRENT_TIMESTAMP)",
                           ("A", vectors[0].tobytes(), stream.getvalue()))
            with TestClient(main.app) as client, patch.object(main, "extract_faces") as extract:
                for index, name in [(2, "B"), (1, "A")]:
                    extract.return_value = ([[0, 0, 60, 60]], vectors[[index]])
                    self.assertEqual(client.post("/enroll", files=files, data={"name": name}).status_code, 200)
                a, b = client.get("/gallery").json()
                newest, original = [p["url"] for p in a["photos"]]
                self.assertEqual(client.delete(newest).json()["samples"], 1)
                self.assertEqual(client.get(newest).status_code, 404)
                self.assertEqual(client.delete(newest).status_code, 404)
                extract.return_value = ([[0, 0, 60, 60]], vectors[[0]])
                self.assertEqual(client.post("/image", files=files).json()["faces"][0]["name"], "A")
                self.assertEqual(client.delete(original).json()["samples"], 0)
                self.assertEqual(client.get("/health").json()["gallery_size"], 1)
                self.assertEqual(client.post("/image", files=files).json()["faces"][0]["name"], "Unknown")
                self.assertEqual(client.get("/gallery").json(), [b])
            with TestClient(main.app) as client:
                self.assertEqual(client.get("/gallery").json(), [b])
                self.assertEqual(client.get(original).status_code, 404)
                self.assertEqual(client.delete(b["photos"][0]["url"]).json()["samples"], 0)
                self.assertEqual(client.get("/gallery").json(), [])
