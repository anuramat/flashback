"""The models. Only scan and search may import this module."""

import os
from functools import cache
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime
import torch
from huggingface_hub import snapshot_download
from insightface.app import FaceAnalysis
from PIL import Image
from transformers import AutoModel, AutoProcessor

CHECKPOINT = "google/siglip2-so400m-patch14-384"
REVISION = "e8e487298228002f3d8a82e0cd5c8ea9c567f57f"


def weights() -> Path:
    cache_home = os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache"
    return Path(cache_home) / "flashback"


def checkpoint() -> Path:
    """The embedding checkpoint, downloaded on first use.

    Loaded from a plain directory, it never asks the network for updates.
    """
    path = weights() / "siglip2-so400m-patch14-384"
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
    model = AutoModel.from_pretrained(checkpoint())
    # Half precision on a GPU: several times faster, and embeddings are stored
    # as float16 anyway. It also keeps clear of ROCm's float32 attention
    # kernel, which returns garbage on gfx1151 (AOTriton 0.12).
    dtype = torch.float32 if device == "cpu" else torch.float16
    processor = AutoProcessor.from_pretrained(checkpoint())
    return model.to(device, dtype).eval(), processor


def normalised(features: torch.Tensor) -> np.ndarray:
    return torch.nn.functional.normalize(features[0].float(), dim=0).cpu().numpy()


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
def face_analyser(device: str) -> FaceAnalysis:
    providers = (
        ["CPUExecutionProvider"]
        if device == "cpu"
        else onnxruntime.get_available_providers()
    )
    analyser = FaceAnalysis(
        "buffalo_l",
        root=str(weights()),
        allowed_modules=["detection", "landmark_2d_106", "recognition"],
        providers=providers,
    )
    analyser.prepare(0, det_size=(640, 640))
    return analyser


def detect_faces(rgb: np.ndarray, device: str) -> list[Any]:
    """InsightFace faces: bbox, det_score, landmark_2d_106, normed_embedding."""
    return face_analyser(device).get(np.ascontiguousarray(rgb[:, :, ::-1]))
