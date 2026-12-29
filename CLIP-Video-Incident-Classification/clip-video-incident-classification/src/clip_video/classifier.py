"""Reusable, prompt-ensembled zero-shot OpenCLIP video classifier."""

from dataclasses import asdict, dataclass
from importlib.resources import files
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image

from .scoring import DEFAULT_MAX_CLASSES, POOLING_MODES, normalized_scores, pool_logits
from .video_io import load_video_frames

RESERVED_COLUMNS = {"video_name", "video_path", "top_prediction", "top_score"}


def validate_prompts(prompts: dict[str, list[str]]) -> dict[str, list[str]]:
    if not isinstance(prompts, dict) or not prompts:
        raise ValueError("Provide a nonempty mapping of class names to prompt lists.")
    result = {}
    for label, texts in prompts.items():
        if not isinstance(label, str) or not label.strip() or label in RESERVED_COLUMNS:
            raise ValueError(f"Invalid or reserved class name: {label!r}")
        if not isinstance(texts, list) or not texts or any(
            not isinstance(t, str) or not t.strip() for t in texts
        ):
            raise ValueError(f"Class {label!r} must have a nonempty list of text prompts.")
        result[label] = list(texts)
    return result


def load_prompts(path: str | Path | None = None) -> dict[str, list[str]]:
    """Load the original five classes and 16 prompts, or a custom JSON file."""
    source = files("clip_video").joinpath("default_prompts.json") if path is None else Path(path)
    return validate_prompts(json.loads(source.read_text(encoding="utf-8")))


@dataclass(frozen=True)
class ClassifierConfig:
    model_name: str = "ViT-B-32"
    pretrained: str = "laion2b_s34b_b79k"
    num_frames: int = 48
    pooling: str = "hybrid"
    topk: int | None = None
    logit_scale: float = 100.0
    device: str = "auto"
    batch_size: int | None = None
    backend: str = "auto"
    max_classes: tuple[str, ...] = DEFAULT_MAX_CLASSES

    def __post_init__(self):
        if self.num_frames <= 0 or (self.batch_size is not None and self.batch_size <= 0):
            raise ValueError("num_frames and batch_size must be positive")
        if self.pooling not in POOLING_MODES:
            raise ValueError(f"pooling must be one of {POOLING_MODES}")
        if self.topk is not None and not 1 <= self.topk <= self.num_frames:
            raise ValueError("topk must be between 1 and num_frames")
        if not math.isfinite(self.logit_scale) or self.logit_scale <= 0:
            raise ValueError("logit_scale must be finite and positive")
        if self.backend not in {"auto", "decord", "opencv"}:
            raise ValueError("backend must be auto, decord, or opencv")


class VideoClassifier:
    """Load the pretrained model and class text features once per run."""

    def __init__(
        self, prompts: dict[str, list[str]] | None = None,
        config: ClassifierConfig | None = None,
    ):
        import torch
        import open_clip

        self.config = config or ClassifierConfig()
        self.prompts = load_prompts() if prompts is None else validate_prompts(prompts)
        self.labels = list(self.prompts)
        self.torch = torch
        cfg = self.config
        self.device = torch.device(
            ("cuda" if torch.cuda.is_available() else "cpu")
            if cfg.device == "auto" else cfg.device
        )
        self.batch_size = cfg.batch_size or (16 if self.device.type == "cuda" else 4)
        model, _, self.preprocess = open_clip.create_model_and_transforms(
            cfg.model_name, pretrained=cfg.pretrained
        )
        self.model = model.to(self.device).eval()
        self.tokenizer = open_clip.get_tokenizer(cfg.model_name)
        self.text_features = self._encode_text()

    def _encode_text(self):
        torch = self.torch
        all_prompts = [p for texts in self.prompts.values() for p in texts]
        with torch.inference_mode():
            tokens = self.tokenizer(all_prompts).to(self.device)
            embeddings = torch.nn.functional.normalize(
                self.model.encode_text(tokens).float(), dim=-1
            )
            features, start = [], 0
            for texts in self.prompts.values():
                end = start + len(texts)
                centroid = embeddings[start:end].mean(dim=0)
                features.append(torch.nn.functional.normalize(centroid, dim=0))
                start = end
            return torch.stack(features)

    def classify(self, video_path: str | Path) -> dict[str, float]:
        """Return the class scores (descending order)."""
        torch = self.torch
        cfg = self.config
        frames = load_video_frames(video_path, cfg.num_frames, cfg.backend)
        frame_logits = []
        with torch.inference_mode():
            for start in range(0, len(frames), self.batch_size):
                batch = frames[start:start + self.batch_size]
                inputs = torch.stack([
                    self.preprocess(Image.fromarray(frame)) for frame in batch
                ]).to(self.device)
                features = torch.nn.functional.normalize(
                    self.model.encode_image(inputs).float(), dim=-1
                )
                logits = cfg.logit_scale * (features @ self.text_features.T)
                frame_logits.append(logits.cpu().numpy())

        pooled = pool_logits(
            np.concatenate(frame_logits), self.labels, cfg.pooling, cfg.topk, cfg.max_classes
        )
        scores = normalized_scores(pooled)
        return dict(sorted(zip(self.labels, map(float, scores)), key=lambda item: -item[1]))

    def metadata(self) -> dict:
        return {
            "config": asdict(self.config),
            "resolved_device": str(self.device),
            "resolved_batch_size": self.batch_size,
            "class_prompts": self.prompts,
        }
