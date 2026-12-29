"""Command-line entry point for classification and plotting."""

import argparse
import importlib.metadata
import logging
from pathlib import Path
import platform

from .batch import discover_videos, run_batch, write_run_metadata
from .classifier import ClassifierConfig, VideoClassifier, load_prompts
from .scoring import DEFAULT_MAX_CLASSES, POOLING_MODES


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Zero-shot OpenCLIP video incident classification.")
    sub = parser.add_subparsers(dest="command", required=True)
    batch = sub.add_parser("classify", help="Classify a directory of MP4 videos.")
    batch.add_argument("--video-dir", type=Path, required=True)
    batch.add_argument("--output", type=Path, default=Path("results/classification.csv"))
    batch.add_argument("--start", type=int, help="First numbered MP4 (inclusive).")
    batch.add_argument("--end", type=int, help="Last numbered MP4 (inclusive).")
    batch.add_argument("--model", default="ViT-B-32")
    batch.add_argument("--pretrained", default="laion2b_s34b_b79k")
    batch.add_argument("--num-frames", type=int, default=48)
    batch.add_argument("--pooling", choices=POOLING_MODES, default="hybrid")
    batch.add_argument("--topk", type=int, default=None)
    batch.add_argument("--logit-scale", type=float, default=100.0)
    batch.add_argument("--device", default="auto", help="auto, cpu, cuda, cuda:0, etc.")
    batch.add_argument("--batch-size", type=int)
    batch.add_argument("--backend", choices=["auto", "decord", "opencv"], default="auto")
    batch.add_argument("--prompts", type=Path, help="JSON mapping class labels to prompt lists.")
    batch.add_argument("--max-classes", nargs="*", default=list(DEFAULT_MAX_CLASSES),
                       help="Classes using maximum pooling in hybrid mode.")
    plot = sub.add_parser("plot", help="Plot a video's scores from the output CSV.")
    plot.add_argument("--csv", type=Path, required=True)
    plot.add_argument("--video", required=True)
    plot.add_argument("--output", type=Path, default=Path("results/classification_plot.png"))
    return parser


def environment_metadata() -> dict:
    versions = {}
    for name in ("torch", "torchvision", "open-clip-torch", "numpy", "Pillow",
                 "opencv-python", "opencv-python-headless", "decord", "matplotlib"):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            pass
    return {"python": platform.python_version(), "platform": platform.system(),
            "package_versions": versions}


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    try:
        if args.command == "plot":
            import matplotlib.pyplot as plt
            from .visualization import plot_scores

            fig = plot_scores(args.csv, args.video, args.output)
            plt.close(fig)
            print(f"Plot saved to {args.output}")
            return 0

        # Check the dataset before downloading or initializing model weights.
        paths, _ = discover_videos(args.video_dir, args.start, args.end)
        if not paths:
            raise ValueError(f"No MP4 videos found in {args.video_dir}")
        config = ClassifierConfig(
            model_name=args.model, pretrained=args.pretrained, num_frames=args.num_frames,
            pooling=args.pooling, topk=args.topk, logit_scale=args.logit_scale,
            device=args.device, batch_size=args.batch_size, backend=args.backend,
            max_classes=tuple(args.max_classes),
        )
        classifier = VideoClassifier(load_prompts(args.prompts), config)
        summary = run_batch(classifier, args.video_dir, args.output, args.start, args.end)
        metadata_path = args.output.with_suffix(".run.json")
        write_run_metadata(metadata_path, {
            **classifier.metadata(),
            **environment_metadata(),
            "selection": {"start": args.start, "end": args.end},
        }, summary)
        print(f"Processed: {summary.processed}; missing: {len(summary.missing)}; failed: {len(summary.failed)}")
        print(f"CSV: {args.output}\nRun metadata: {metadata_path}")
        # Partial success is visible to both interactive users and automated experiments.
        return 2 if summary.failed or summary.missing else 0
    except (OSError, ValueError, RuntimeError, ImportError) as exc:
        logging.error("%s", exc)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
