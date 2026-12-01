"""The models. Only scan and search may import this module."""

import threading
import warnings
from functools import cache
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import onnxruntime
import torch
from huggingface_hub import snapshot_download
from insightface.app.common import Face
from insightface.model_zoo import SCRFD, ArcFaceONNX, Landmark
from insightface.utils import ensure_available, face_align
from PIL import Image
from transformers import AutoModel, AutoProcessor, logging

from flashback import store

CHECKPOINT = "google/siglip2-so400m-patch14-384"
REVISION = "e8e487298228002f3d8a82e0cd5c8ea9c567f57f"
SIDE = 384  # of the square images the checkpoint takes
LOADING = threading.Lock()  # several threads ask for the face models at once

# insightface aligns faces through a call that scikit-image has deprecated
warnings.filterwarnings("ignore", category=FutureWarning, module="insightface")


def checkpoint() -> Path:
    """The embedding checkpoint, downloaded on first use.

    Loaded from a plain directory, it never asks the network for updates.
    """
    path = store.cache_home() / "siglip2-so400m-patch14-384"
    if not path.exists():
        partial = path.with_suffix(".part")
        snapshot_download(CHECKPOINT, revision=REVISION, local_dir=partial)
        partial.rename(path)
    return path


def default_device() -> str:
    return str(torch.accelerator.current_accelerator() or "cpu")


@cache
def embedder(device: str) -> tuple[Any, Any]:
    """The embedding model and its processor; the only place that loads them."""
    path = checkpoint()
    # Loading draws a progress bar, and warnings about token ids that the
    # model never uses. Silenced only here, so that the download has its bar.
    logging.set_verbosity_error()
    logging.disable_progress_bar()
    model = AutoModel.from_pretrained(path)
    # Half precision on a GPU: several times faster, and embeddings are stored
    # as float16 anyway. It also keeps clear of ROCm's float32 attention
    # kernel, which returns garbage on gfx1151 (AOTriton 0.12).
    dtype = torch.float32 if device == "cpu" else torch.float16
    processor = AutoProcessor.from_pretrained(path)
    return model.to(device, dtype).eval(), processor


def normalised(features: torch.Tensor) -> np.ndarray:
    return torch.nn.functional.normalize(features[0].float(), dim=0).cpu().numpy()


def thumbnail(image: Image.Image) -> Image.Image:
    """The image as the processor would resize it, which it is slow at.

    Needs no model, so any thread can make it ahead of embed_image.
    """
    return image.resize((SIDE, SIDE), Image.Resampling.BILINEAR)


@torch.inference_mode()
def embed_image(image: Image.Image, device: str) -> np.ndarray:
    model, processor = embedder(device)
    inputs = processor(images=image, return_tensors="pt").to(device)
    return normalised(model.get_image_features(**inputs).pooler_output)


@torch.inference_mode()
def embed_text(text: str, device: str) -> np.ndarray:
    model, processor = embedder(device)
    # lower case, padded to 64 tokens: what the checkpoint was trained on
    inputs = processor(
        text=[text.lower()], padding="max_length", max_length=64, return_tensors="pt"
    ).to(device)
    return normalised(model.get_text_features(**inputs).pooler_output)


@cache
def face_models() -> tuple[Any, Any, Any]:
    """Detection, landmarks and recognition; the only place that loads them.

    They run on the CPU, where any number of threads can use them at once.
    """
    directory = Path(
        ensure_available("models", "buffalo_l", root=str(store.cache_home()))
    )
    options = onnxruntime.SessionOptions()
    # Idle threads that spin starve every other thread pool of the process.
    options.add_session_config_entry("session.intra_op.allow_spinning", "0")
    # errors only: every batch of faces draws a warning, since the recognition
    # model declares batches of one
    options.log_severity_level = 3

    def load(model: Any, file: str) -> Any:
        path = str(directory / file)
        session = onnxruntime.InferenceSession(path, options, ["CPUExecutionProvider"])
        return model(path, session)

    detector = load(SCRFD, "det_10g.onnx")
    detector.prepare(0, input_size=(640, 640))
    landmarks = load(Landmark, "2d106det.onnx")
    return detector, landmarks, load(ArcFaceONNX, "w600k_r50.onnx")


def detect_faces(rgb: np.ndarray) -> list[Any]:
    """InsightFace faces: bbox, det_score, landmark_2d_106, normed_embedding."""
    with LOADING:
        detector, landmarks, recogniser = face_models()
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    boxes, points = detector.detect(bgr)
    found = [
        Face(bbox=box[:4], kps=kps, det_score=box[4])
        for box, kps in zip(boxes, points, strict=True)
    ]
    for face in found:
        landmarks.get(bgr, face)
    if found:
        # recognition takes half the time per face in one batch
        crops = [
            face_align.norm_crop(bgr, face.kps, recogniser.input_size[0])
            for face in found
        ]
        for face, embedding in zip(found, recogniser.get_feat(crops), strict=True):
            face.embedding = embedding
    return found
