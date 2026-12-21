from pathlib import Path
from fastapi.staticfiles import StaticFiles
from backend.main import app

BASE_DIR = Path(__file__).resolve().parent.parent

app.mount(
    "/app",
    StaticFiles(directory=BASE_DIR / "frontend", html=True),
    name="frontend"
)