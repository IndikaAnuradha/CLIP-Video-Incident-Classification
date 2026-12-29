"""Lightweight tests that do not require pretrained weights or PyTorch."""

import csv
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from clip_video.batch import discover_videos, run_batch, write_run_metadata
from clip_video.classifier import ClassifierConfig, load_prompts, validate_prompts
from clip_video.scoring import pool_logits, normalized_scores
from clip_video.video_io import load_video_frames, sample_indices
from clip_video.visualization import plot_scores


class SamplingTests(unittest.TestCase):
    def test_uniform_indices(self):
        np.testing.assert_array_equal(sample_indices(9, 5), [0, 2, 4, 6, 8])
        np.testing.assert_array_equal(sample_indices(3, 5), [0, 0, 1, 2, 2])
        np.testing.assert_array_equal(sample_indices(1, 4), [0, 0, 0, 0])
        with self.assertRaises(ValueError):
            sample_indices(0, 48)

    def test_opencv_preserves_repeated_indices_and_rgb(self):
        class MockCapture:
            def __init__(self, _):
                self.i = 0

            def isOpened(self):
                return True

            def get(self, _):
                return 3

            def read(self):
                if self.i >= 3:
                    return False, None
                value = self.i
                self.i += 1
                return True, np.array([[[100, 50, value]]], dtype=np.uint8)

            def release(self):
                pass

        class MockCV2:
            VideoCapture = MockCapture
            CAP_PROP_FRAME_COUNT = 7
            COLOR_BGR2RGB = 1

            @staticmethod
            def cvtColor(frame, _):
                return frame[..., ::-1]

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "test.mp4"
            path.touch()
            with patch.dict(sys.modules, {"cv2": MockCV2}):
                frames = load_video_frames(path, 5, backend="opencv")
            np.testing.assert_array_equal(frames[:, 0, 0, 0], [0, 0, 1, 2, 2])
            np.testing.assert_array_equal(frames[:, 0, 0, 2], [100] * 5)

    def test_decoder_fallback(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "test.mp4"
            path.touch()
            expected = np.zeros((4, 2, 2, 3), dtype=np.uint8)
            with patch("clip_video.video_io._load_decord", side_effect=ImportError), patch(
                "clip_video.video_io._load_opencv", return_value=expected
            ) as fallback:
                np.testing.assert_array_equal(load_video_frames(path, 4), expected)
                fallback.assert_called_once_with(path, 4)

    def test_missing_video(self):
        with self.assertRaises(FileNotFoundError):
            load_video_frames("not-a-real-video.mp4", 48)


class PoolingTests(unittest.TestCase):
    def setUp(self):
        self.logits = np.array([[10, 1], [2, 4], [4, 8]], dtype=np.float32)
        self.labels = ["Knife Threat", "Running"]

    def test_pooling_modes(self):
        np.testing.assert_allclose(pool_logits(self.logits, self.labels, "mean"), [16/3, 13/3])
        np.testing.assert_allclose(pool_logits(self.logits, self.labels, "max"), [10, 8])
        np.testing.assert_allclose(pool_logits(self.logits, self.labels, "topk", 2), [7, 6])
        np.testing.assert_allclose(pool_logits(self.logits, self.labels, "hybrid", 2), [10, 6])

    def test_default_topk(self):
        values = np.arange(48).reshape(48, 1)
        np.testing.assert_allclose(pool_logits(values, ["Running"], "topk"), [43.5])

    def test_stable_normalization(self):
        scores = normalized_scores(np.array([1000, 1001, 1002]))
        self.assertAlmostEqual(float(scores.sum()), 1.0)
        self.assertEqual(int(scores.argmax()), 2)
        self.assertTrue(np.all(np.isfinite(scores)))

    def test_invalid_input(self):
        with self.assertRaises(ValueError):
            pool_logits(self.logits, self.labels, "incorrect")
        with self.assertRaises(ValueError):
            pool_logits(self.logits, self.labels, "topk", 4)


class ConfigTests(unittest.TestCase):
    def test_original_prompts(self):
        prompts = load_prompts()
        self.assertEqual(list(prompts), [
            "Knife Threat", "Handgun Pointing", "Physical Fighting",
            "Running", "Normal / No incident",
        ])
        self.assertEqual(sum(map(len, prompts.values())), 16)
        self.assertEqual(ClassifierConfig().pooling, "hybrid")

    def test_invalid_prompts(self):
        for invalid in ({}, {"A": []}, {"A": "not a list"}, {"top_score": ["p"]}):
            with self.assertRaises(ValueError):
                validate_prompts(invalid)

    def test_invalid_configuration(self):
        with self.assertRaises(ValueError):
            ClassifierConfig(num_frames=0)
        with self.assertRaises(ValueError):
            ClassifierConfig(topk=49)


class BatchTests(unittest.TestCase):
    class FakeClassifier:
        labels = ["Class A", "Class B"]

        def classify(self, path):
            if path.name == "2.mp4":
                raise ValueError("test failure")
            return {"Class A": 0.25, "Class B": 0.75}

    def test_discovery_and_partial_export(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in ("10.mp4", "1.mp4", "2.mp4", "ignore.txt"):
                (root / name).touch()
            files, missing = discover_videos(root)
            self.assertEqual([p.name for p in files], ["1.mp4", "2.mp4", "10.mp4"])
            self.assertEqual(missing, [])
            output = root / "results" / "scores.csv"
            summary = run_batch(self.FakeClassifier(), root, output, 1, 3)
            self.assertEqual(summary.processed, 1)
            self.assertEqual(summary.missing, ["3.mp4"])
            self.assertEqual(summary.failed[0]["video_name"], "2.mp4")
            with output.open(newline="", encoding="utf-8") as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["video_path"], "1.mp4")
            self.assertEqual(rows[0]["top_prediction"], "Class B")
            self.assertEqual(float(rows[0]["top_score"]), 0.75)
            meta = output.with_suffix(".run.json")
            write_run_metadata(meta, {"test": True}, summary)
            self.assertEqual(json.loads(meta.read_text())["batch_summary"]["processed"], 1)

    def test_failed_batch_does_not_replace_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "2.mp4").touch()
            output = root / "scores.csv"
            output.write_text("previous results")
            with self.assertRaises(RuntimeError):
                run_batch(self.FakeClassifier(), root, output)
            self.assertEqual(output.read_text(), "previous results")

    def test_plot_from_csv(self):
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        root = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "plot.png"
            fig = plot_scores(root / "examples/illustrative_scores.csv", "example.mp4", output)
            self.assertEqual(len(fig.axes[0].patches), 5)
            self.assertGreater(output.stat().st_size, 1000)
            plt.close(fig)


if __name__ == "__main__":
    unittest.main()
