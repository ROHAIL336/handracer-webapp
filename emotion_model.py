"""Pretrained facial expression recognition model loader and inference wrapper.

Uses the ONNX Model Zoo FER+ convolutional neural network (`emotion-ferplus-8.onnx`)
via ONNX Runtime for fast, local CPU inference without uploading any user frames.

Note on ethics: Output labels represent probabilistic estimates of *visible
facial expressions* rather than true internal emotional states.
"""

from pathlib import Path
from typing import Callable, Deque, Dict, Optional, Tuple

import numpy as np
import onnxruntime as ort
import requests

from utils.preprocessing import preprocess_face, smooth_probabilities, softmax

# Exact class order for ONNX Model Zoo FER+ (emotion-ferplus-8.onnx)
FERPLUS_LABELS: Tuple[str, ...] = (
    "Neutral",
    "Happy",
    "Surprise",
    "Sad",
    "Angry",
    "Disgust",
    "Fear",
    "Contempt",
)

MODEL_URLS: Tuple[str, ...] = (
    "https://huggingface.co/onnxmodelzoo/emotion-ferplus-8/resolve/main/emotion-ferplus-8.onnx",
    "https://github.com/onnx/models/raw/main/validated/vision/body_analysis/emotion_ferplus/model/emotion-ferplus-8.onnx",
)

DEFAULT_MODEL_PATH = (
    Path(__file__).resolve().parent / "models" / "emotion_model" / "emotion-ferplus-8.onnx"
)


class ModelNotFoundError(FileNotFoundError):
    """Raised when the pretrained ONNX model file is missing from disk."""


def download_pretrained_model(
    destination: Path = DEFAULT_MODEL_PATH,
    progress_callback: Optional[Callable[[str], None]] = None,
    timeout: int = 30,
) -> Path:
    """Download ``emotion-ferplus-8.onnx`` from official model mirrors.

    Downloads to a temporary file first and renames on completion so an
    interrupted download never leaves a corrupted model file behind.
    """
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temp_path = destination.with_suffix(".onnx.tmp")

    last_exception: Optional[Exception] = None
    for url in MODEL_URLS:
        try:
            if progress_callback:
                progress_callback(f"Downloading FER+ model from {url.split('/')[2]}...")

            with requests.get(url, stream=True, timeout=timeout) as response:
                response.raise_for_status()
                with open(temp_path, "wb") as file_handle:
                    for chunk in response.iter_content(chunk_size=65536):
                        if chunk:
                            file_handle.write(chunk)

            if temp_path.stat().st_size < 1_000_000:
                raise RuntimeError("Downloaded model file is unexpectedly small.")

            temp_path.replace(destination)
            if progress_callback:
                progress_callback("Pretrained FER+ model downloaded successfully.")
            return destination
        except Exception as exc:  # noqa: BLE001 - try fallback mirror on any download error
            last_exception = exc
            if temp_path.exists():
                temp_path.unlink(missing_ok=True)

    raise RuntimeError(
        "Failed to download pretrained emotion model from all mirrors. "
        f"Last error: {last_exception}"
    )


class EmotionClassifier:
    """Runs local deep-learning inference on cropped face ROIs using ONNX Runtime."""

    def __init__(
        self,
        model_path: Optional[Path] = None,
        auto_download: bool = True,
    ) -> None:
        self.model_path = Path(model_path) if model_path else DEFAULT_MODEL_PATH
        self.labels = FERPLUS_LABELS

        if not self.model_path.is_file():
            if auto_download:
                download_pretrained_model(self.model_path)
            else:
                raise ModelNotFoundError(
                    f"Pretrained model not found at: {self.model_path}. "
                    "Download emotion-ferplus-8.onnx into models/emotion_model/."
                )

        # Restrict ONNX threads slightly so UI thread stays snappy on laptops
        session_options = ort.SessionOptions()
        session_options.intra_op_num_threads = 2
        session_options.inter_op_num_threads = 1

        self._session = ort.InferenceSession(
            str(self.model_path),
            sess_options=session_options,
            providers=["CPUExecutionProvider"],
        )
        self._input_name = self._session.get_inputs()[0].name
        self._output_name = self._session.get_outputs()[0].name

    def predict(
        self,
        face_roi: np.ndarray,
        history: Optional[Deque[np.ndarray]] = None,
    ) -> Tuple[str, float, Dict[str, float]]:
        """Predict visible facial expression probabilities for one face ROI.

        Returns:
            (top_label, top_confidence, {label: probability})
        """
        input_tensor = preprocess_face(face_roi, target_size=(64, 64))
        raw_outputs = self._session.run(
            [self._output_name],
            {self._input_name: input_tensor},
        )[0]

        probs = softmax(raw_outputs)
        if history is not None:
            probs = smooth_probabilities(history, probs)

        prob_dict = {
            label: float(prob)
            for label, prob in zip(self.labels, probs)
        }
        top_idx = int(np.argmax(probs))
        top_label = self.labels[top_idx]
        top_confidence = float(probs[top_idx])

        return top_label, top_confidence, prob_dict


if __name__ == "__main__":
    # Quick standalone test: ensures model exists and runs dummy inference
    classifier = EmotionClassifier(auto_download=True)
    dummy_face = np.full((64, 64, 3), 128, dtype=np.uint8)
    label, conf, all_probs = classifier.predict(dummy_face)
    print(f"Model loaded from: {classifier.model_path}")
    print(f"Dummy inference -> {label} ({conf * 100:.1f}%)")
