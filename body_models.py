"""Downloader and manager for MediaPipe Hand and Pose landmarker task models.

Models are downloaded once into ``models/body_models/`` and executed 100% locally.
"""

from pathlib import Path
from typing import Callable, Dict, Optional, Tuple

import requests

MODELS_DIR = Path(__file__).resolve().parent / "models" / "body_models"

MODEL_SPECS: Dict[str, Tuple[str, str]] = {
    "hand": (
        "hand_landmarker.task",
        "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task",
    ),
    "pose": (
        "pose_landmarker_lite.task",
        "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/latest/pose_landmarker_lite.task",
    ),
}


def download_file(
    url: str,
    destination: Path,
    timeout: int = 45,
) -> Path:
    """Download a model file atomically using a temporary file."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    temp_path = destination.with_suffix(".tmp")

    try:
        with requests.get(url, stream=True, timeout=timeout) as response:
            response.raise_for_status()
            with open(temp_path, "wb") as handle:
                for chunk in response.iter_content(chunk_size=65536):
                    if chunk:
                        handle.write(chunk)

        if temp_path.stat().st_size < 500_000:
            raise RuntimeError(f"Downloaded file looks incomplete: {destination.name}")

        temp_path.replace(destination)
        return destination
    except Exception:
        if temp_path.exists():
            temp_path.unlink(missing_ok=True)
        raise


def ensure_body_models(
    models_dir: Path = MODELS_DIR,
    progress_callback: Optional[Callable[[str], None]] = None,
) -> Dict[str, Path]:
    """Ensure both MediaPipe Hand and Pose ``.task`` models exist locally."""
    resolved: Dict[str, Path] = {}
    for key, (filename, url) in MODEL_SPECS.items():
        path = models_dir / filename
        if not path.is_file():
            if progress_callback:
                progress_callback(f"Downloading {filename}...")
            download_file(url, path)
        resolved[key] = path

    if progress_callback:
        progress_callback("Hand and Pose models ready.")
    return resolved


if __name__ == "__main__":
    paths = ensure_body_models(progress_callback=print)
    for name, model_path in paths.items():
        size_mb = model_path.stat().st_size / (1024 * 1024)
        print(f"{name}: {model_path} ({size_mb:.2f} MB)")
