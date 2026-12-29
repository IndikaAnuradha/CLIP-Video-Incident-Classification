"""Uniform RGB frame sampling with a Decord/OpenCV fallback."""

from pathlib import Path
import logging

import numpy as np

LOGGER = logging.getLogger(__name__)


def sample_indices(total_frames: int, num_frames: int) -> np.ndarray:
    """Return exactly num_frames ordered indices, including repeats if needed."""
    if total_frames <= 0 or num_frames <= 0:
        raise ValueError("Both total_frames and num_frames must be positive.")
    return np.rint(np.linspace(0, total_frames - 1, num_frames)).astype(np.int64)


def _load_decord(path: Path, num_frames: int) -> np.ndarray:
    from decord import VideoReader, cpu

    reader = VideoReader(str(path), ctx=cpu(0))
    indices = sample_indices(len(reader), num_frames)
    return reader.get_batch(indices).asnumpy()


def _open_capture(cv2, path: Path):
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        capture.release()
        raise OSError(f"OpenCV could not open {path}")
    return capture


def _actual_frame_count(cv2, path: Path) -> int:
    capture = _open_capture(cv2, path)
    count = 0
    try:
        while True:
            ok, _ = capture.read()
            if not ok:
                break
            count += 1
    finally:
        capture.release()
    return count


def _read_selected(cv2, path: Path, indices: np.ndarray) -> np.ndarray:
    """Decode sequentially; preserve repeated indices and avoid buffering all frames."""
    capture = _open_capture(cv2, path)
    selected = []
    wanted = 0
    frame_index = 0
    try:
        while wanted < len(indices):
            ok, frame = capture.read()
            if not ok:
                raise ValueError(f"Could not decode requested frame {indices[wanted]}")
            if frame_index == indices[wanted]:
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                while wanted < len(indices) and frame_index == indices[wanted]:
                    selected.append(rgb)
                    wanted += 1
            frame_index += 1
    finally:
        capture.release()
    return np.stack(selected)


def _load_opencv(path: Path, num_frames: int) -> np.ndarray:
    import cv2

    capture = _open_capture(cv2, path)
    try:
        reported = capture.get(cv2.CAP_PROP_FRAME_COUNT)
        count = int(reported) if np.isfinite(reported) and reported > 0 else 0
    finally:
        capture.release()

    if count > 0:
        try:
            return _read_selected(cv2, path, sample_indices(count, num_frames))
        except ValueError:
            LOGGER.warning("Frame-count metadata appears inaccurate; recounting %s", path.name)

    count = _actual_frame_count(cv2, path)
    return _read_selected(cv2, path, sample_indices(count, num_frames))


def load_video_frames(
    path: str | Path, num_frames: int = 48, backend: str = "auto"
) -> np.ndarray:
    """Return RGB uint8 frames of shape (T, H, W, 3).

    Auto tries optional Decord first and falls back to OpenCV. Explicit backend
    selection is useful for recording a consistent experimental configuration.
    """
    path = Path(path)
    if num_frames <= 0:
        raise ValueError("num_frames must be positive")
    if not path.is_file():
        raise FileNotFoundError(path)
    if backend not in {"auto", "decord", "opencv"}:
        raise ValueError("backend must be auto, decord, or opencv")

    if backend in {"auto", "decord"}:
        try:
            frames = _load_decord(path, num_frames)
        except Exception as exc:
            if backend == "decord":
                raise
            LOGGER.debug("Decord unavailable or failed for %s: %s", path.name, exc)
            frames = _load_opencv(path, num_frames)
    else:
        frames = _load_opencv(path, num_frames)
    if frames.ndim != 4 or frames.shape[0] != num_frames or frames.shape[-1] != 3:
        raise ValueError(f"Unexpected decoded frame shape: {frames.shape}")
    return frames
