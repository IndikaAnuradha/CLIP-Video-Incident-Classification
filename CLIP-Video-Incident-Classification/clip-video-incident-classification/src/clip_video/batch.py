"""Video discovery and atomic, portable CSV/JSON export."""

import csv
from dataclasses import asdict, dataclass
import json
import logging
from pathlib import Path
import re
import tempfile
from typing import Callable

LOGGER = logging.getLogger(__name__)
BASE_COLUMNS = ["video_name", "video_path", "top_prediction", "top_score"]


@dataclass
class BatchSummary:
    processed: int
    missing: list[str]
    failed: list[dict[str, str]]
    output_csv: str


def discover_videos(
    directory: str | Path, start: int | None = None, end: int | None = None,
) -> tuple[list[Path], list[str]]:
    """Find MP4s by name or select an inclusive numbered range (e.g. 1.mp4–30.mp4)."""
    root = Path(directory)
    if not root.is_dir():
        raise NotADirectoryError(root)
    if (start is None) != (end is None):
        raise ValueError("Provide both start and end, or neither.")
    if start is not None:
        if start < 0 or end < start:
            raise ValueError("Expected 0 <= start <= end.")
        candidates = [root / f"{n}.mp4" for n in range(start, end + 1)]
        return [p for p in candidates if p.is_file()], [p.name for p in candidates if not p.is_file()]

    def natural_key(path):
        return [(0, int(s)) if s.isdigit() else (1, s.lower())
                for s in re.split(r"(\d+)", path.name)]

    return sorted((p for p in root.iterdir() if p.is_file() and p.suffix.lower() == ".mp4"),
                  key=natural_key), []


def _atomic_write(path: Path, writer: Callable) -> None:
    """Write to a temporary sibling then replace; preserve old output on write failure."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", newline="", suffix=".tmp",
            prefix=f".{path.name}.", dir=path.parent, delete=False,
        ) as handle:
            temp = Path(handle.name)
            writer(handle)
        temp.replace(path)
    except PermissionError as exc:
        raise PermissionError(
            f"Cannot write {path}. Close it in Excel and check directory permissions."
        ) from exc
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)


def run_batch(
    classifier, video_dir: str | Path, output_csv: str | Path,
    start: int | None = None, end: int | None = None,
) -> BatchSummary:
    """Classify videos, report missing/failed files, and save successful rows."""
    root = Path(video_dir)
    paths, missing = discover_videos(root, start, end)
    if not paths:
        raise ValueError(f"No MP4 videos found in {root}.")
    output = Path(output_csv)
    rows, failed = [], []
    labels = list(classifier.labels)
    for path in paths:
        LOGGER.info("Processing %s", path.name)
        try:
            scores = classifier.classify(path)
            top = max(labels, key=scores.__getitem__)
            rows.append({
                "video_name": path.name,
                "video_path": path.relative_to(root).as_posix(),
                "top_prediction": top,
                "top_score": scores[top],
                **{label: scores[label] for label in labels},
            })
        except Exception as exc:
            LOGGER.warning("Failed on %s: %s", path.name, exc)
            failed.append({"video_name": path.name, "error": str(exc)})

    summary = BatchSummary(len(rows), missing, failed, str(output))
    if not rows:
        raise RuntimeError(f"All {len(paths)} video classifications failed; no CSV written.")

    def write_csv(handle):
        writer = csv.DictWriter(handle, fieldnames=BASE_COLUMNS + labels)
        writer.writeheader()
        writer.writerows(rows)

    _atomic_write(output, write_csv)
    return summary


def write_run_metadata(path: str | Path, metadata: dict, summary: BatchSummary) -> None:
    """Save configurations and run outcomes in JSON."""
    _atomic_write(Path(path), lambda h: json.dump(
        {**metadata, "batch_summary": asdict(summary)}, h, indent=2, ensure_ascii=False
    ))
