"""Local FastAPI web server for the Hand-Controlled Car Racing Web App."""

from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
import uvicorn

BASE_DIR = Path(__file__).resolve().parent
WEBAPP_DIR = BASE_DIR / "webapp"
MODELS_DIR = BASE_DIR / "models"

app = FastAPI(title="Hand-Controlled Car Racing Web App")

if MODELS_DIR.is_dir():
    app.mount("/models", StaticFiles(directory=str(MODELS_DIR)), name="models")

app.mount("/static", StaticFiles(directory=str(WEBAPP_DIR)), name="static")


@app.get("/")
async def serve_index() -> FileResponse:
    return FileResponse(WEBAPP_DIR / "index.html")


@app.get("/manifest.json")
async def serve_manifest() -> FileResponse:
    return FileResponse(WEBAPP_DIR / "manifest.json", media_type="application/manifest+json")


@app.get("/sw.js")
async def serve_sw() -> FileResponse:
    return FileResponse(WEBAPP_DIR / "sw.js", media_type="application/javascript")


@app.get("/icon.svg")
async def serve_icon() -> FileResponse:
    return FileResponse(WEBAPP_DIR / "icon.svg", media_type="image/svg+xml")


@app.get("/icon-192.png")
async def serve_icon_192() -> FileResponse:
    return FileResponse(WEBAPP_DIR / "icon-192.png", media_type="image/png")


@app.get("/icon-512.png")
async def serve_icon_512() -> FileResponse:
    return FileResponse(WEBAPP_DIR / "icon-512.png", media_type="image/png")


if __name__ == "__main__":
    print("Starting Hand-Controlled Car Racing Web App at http://127.0.0.1:8000")
    uvicorn.run(app, host="127.0.0.1", port=8000, log_level="warning")
