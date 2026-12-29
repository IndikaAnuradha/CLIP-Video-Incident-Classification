# CLIP Video Incident Classification

A zero-shot video classification framework using OpenCLIP for public-space
incident recognition in research videos. The pipeline combines uniform frame
sampling, prompt ensembling, frame-level image–text similarity, class-specific
temporal score pooling, batch inference and CSV-based visualization.

**Research prototype** — no training or fine-tuning is performed by this code.
It is not validated as a real-world surveillance or safety decision system.

## Method

```mermaid
flowchart TD
    A[Input MP4 videos] --> B[Uniform RGB frame sampling]
    B --> C[OpenCLIP image encoder]
    P[Class prompts] --> T[OpenCLIP text encoder]
    T --> E[Normalize, average and normalize per class]
    C --> S[Scaled cosine similarities per frame]
    E --> S
    S --> G[Temporal score pooling]
    G --> N[Softmax relative class scores]
    N --> X[CSV results and plots]
```

Default experiment settings preserve the supplied notebook's active configuration:

| Setting | Default |
|---|---|
| Model | ViT-B-32 |
| Pretrained checkpoint | laion2b_s34b_b79k |
| Sampled frames | 48 (uniform sampling) |
| Text prompts | 16 across 5 classes |
| Similarity scale | 100 (fixed) |
| Temporal pooling | hybrid |
| Top-k | max(1, sampled frames // 6) = 8 by default |
| Compute device | automatic CUDA or CPU |
| Image batch size | 16 on CUDA; 4 on CPU |
| Video decoder | optional Decord, falling back to OpenCV |

### Incident categories

- Knife Threat
- Handgun Pointing
- Physical Fighting
- Running
- Normal / No incident

The original class prompt strings and their order are stored unchanged in
`src/clip_video/default_prompts.json`. Provide another JSON file with a class-to-list
mapping through `--prompts` for other research tasks.

### Temporal pooling

Each individual text embedding is L2-normalized. Text embeddings belonging to a
class are averaged and L2-normalized again. Each sampled frame's normalized image
embedding is compared with every class representation using cosine similarity.
The similarities are scaled by 100 by default.

| Mode | Aggregation per class |
|---|---|
| `hybrid` (default) | Maximum for Knife Threat and Handgun Pointing; top-k mean for other classes |
| `topk` | Mean of the k highest frame scores for every class |
| `max` | Maximum frame score for every class |
| `mean` | Mean score across all sampled frames |

Softmax over pooled class logits produces scores that sum to one. These are
relative scores over the chosen labels, **not calibrated incident probabilities**.
Hybrid pooling is a heuristic designed to emphasize brief appearances; it may
favor designated classes and requires empirical validation.

## Installation

Python 3.10 or later is declared; use a fresh Python 3.11 or 3.12 environment as a
starting point. Select PyTorch and torchvision builds compatible with your
CPU/GPU, drivers and Python environment. CUDA is optional.

From the extracted repository root:

```bash
python -m venv .venv
```

Activate on Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

Activate on Linux/macOS:

```bash
source .venv/bin/activate
```

Then install:

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

For a custom CUDA installation, install a compatible PyTorch/torchvision pair
using the official PyTorch installation instructions before installing the project.
The first classification run may need internet access and disk space to download
the pretrained OpenCLIP checkpoint. Subsequent runs may reuse cached weights.

Optional Decord installation (the available wheels depend on your environment):

```bash
python -m pip install -e ".[decord]"
```

If Decord is unavailable, the OpenCV backend is supported without it. For a
headless Linux environment, if the OpenCV GUI-enabled package causes import
errors, replace it with the compatible `opencv-python-headless` package after
installation. Do not install both OpenCV variants in the same environment.

## Quick start

1. Put authorized MP4 files in `data/`.
2. Run classification (all MP4s in the directory):

```bash
python -m clip_video classify --video-dir data --output results/classification.csv
```

To reproduce the original numbered-file selection and explicit hybrid pooling:

```bash
python -m clip_video classify --video-dir data --start 1 --end 30 --num-frames 48 --pooling hybrid --output results/classification.csv
```

Other supported methods include `--pooling mean`, `--pooling max`, and
`--pooling topk --topk 8`. To force CPU inference use `--device cpu`; use
`--backend opencv` or `--backend decord` to select a decoder explicitly.

Create a plot from the real exported results:

```bash
python -m clip_video plot --csv results/classification.csv --video 1.mp4 --output results/1_scores.png
```

If you do not have a video dataset yet, test the plotting workflow using an
**illustrative, manually constructed** score table (not measured research results):

```bash
python -m clip_video plot --csv examples/illustrative_scores.csv --video example.mp4 --output results/example_scores.png
```

![Illustrative normalized class scores, not measured research results](examples/illustrative_scores.png)

Use `python -m clip_video classify --help` for all parameters.

### Jupyter Notebook

Open `notebooks/video_classification.ipynb` after installing the project into
the same Python environment used by your Jupyter kernel:

```bash
jupyter lab
```

The notebook imports the reusable modules, supports adjustable inputs, exports
results and metadata, and plots a selected result. Its saved outputs have been
cleared. It does not embed duplicate implementations.

### Python API

```python
from clip_video.classifier import ClassifierConfig, VideoClassifier, load_prompts
from clip_video.batch import run_batch

config = ClassifierConfig(num_frames=48, pooling="hybrid")
classifier = VideoClassifier(load_prompts(), config)
summary = run_batch(classifier, "data", "results/classification.csv", 1, 30)
print(summary)
```

## Output and reproducibility

CSV columns: `video_name`, `video_path` (relative to the input directory),
`top_prediction`, `top_score`, then one normalized score per class.
The former notebook's `top_probability` name is replaced by `top_score` for
scientific accuracy. The CLI records model settings, exact prompt strings,
resolved device/batch size, installed package versions, requested selection and
missing/failed files in a companion `.run.json` file.

Successful rows remain available if some files fail; CLI exit status is:
0 for full success, 2 for a partial batch, 1 for a handled failure.
If all videos fail, no new results table is written. CSV files are written via
a temporary sibling file to avoid leaving a partially written table; close the
output file in Excel before rerunning and verify directory write permissions.

For a reproducible experiment, retain the exact input dataset/version, commit
hash, checkpoint identifier, environment and decoder selection, and the
configuration metadata. Pin the versions from a verified working environment;
for example, run `python -m pip freeze > results/environment.txt`.
This release does not claim tested dependency versions that were unavailable
during packaging. Auto decoder selection and hardware/backend differences may
affect numerical results.

## Repository structure

```text
src/clip_video/                    Reusable implementation
  classifier.py                   OpenCLIP model and prompt ensembling
  default_prompts.json            Original class prompts
  video_io.py                     Uniform frame sampling and decoding
  scoring.py                      Temporal pooling and normalized scores
  batch.py                        Batch processing and CSV/JSON export
  visualization.py                Plots directly from CSV
  cli.py                          Command-line interface
notebooks/                        Clean Jupyter workflow
tests/                            Lightweight unit tests
data/                             Local datasets (ignored by Git)
results/                          Local results (ignored by Git)
examples/                         Illustrative CSV score table
pyproject.toml                    Package and dependency metadata
requirements.txt                  Notebook-friendly installation
CITATION.cff                      Software citation metadata
```

## Tests

```bash
python -m unittest discover -s tests -v
```

These tests check frame-index sampling, fallback behavior, pooling, score
normalization, prompt validation, batch export and plotting using simulated inputs.
They do not download model weights or require a real video dataset. A full
integration run with the chosen checkpoint, decoder and actual videos is needed
before reporting scientific results.

## Limitations and responsible use

- Frame-level CLIP features with temporal aggregation are not explicit motion
  modeling or a trained temporal video encoder.
- Uniform sampling may miss brief events; results depend on the prompts,
  available labels, generated-video quality and frame selection.
- Softmax forces a relative comparison among candidate classes. It does not
  establish that an incident actually occurred.
- Hybrid pooling can increase false-positive scores for certain classes.
- No measured performance, fairness or generalization claims are made here.
  Validate on independent annotated videos, including normal scenes and
  diverse conditions, before drawing conclusions.
- Use authorized data, respect privacy, and do not treat these research scores
  as an automatic basis for decisions about individuals.

## Citation and publishing

Author: Indika Balapuwaduge. See `CITATION.cff` for software citation metadata.
A repository URL, DOI and related publication can be added when verified.

No software license has been selected by the author in this package. Before
publishing, select an appropriate license if you have the necessary rights
and check any institutional, collaborator, dataset and pretrained-model terms.
Third-party dependencies and models have their own licensing requirements.
No model weights or research video files are bundled.

## Acknowledgment

This implementation uses OpenCLIP and the PyTorch ecosystem, with OpenCV and
optional Decord for video decoding.
