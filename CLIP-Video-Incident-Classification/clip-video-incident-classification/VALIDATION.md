# Packaging validation

## Completed checks

- Python source files and all notebook code cells compile without syntax errors.
- Original active class labels and all 16 prompt strings retained.
- Notebook execution counts and outputs cleared.
- 14 lightweight unit tests passed using Python 3.12, with NumPy, Pillow and
  Matplotlib available locally.
- CLI help and the plotting command tested successfully with the synthetic CSV.
- Built and installed the package wheel locally without fetching dependencies; verified packaged prompt resources.

## Not yet verified

- Full model download, initialization and inference with PyTorch/OpenCLIP.
- Real video decoding with Decord/OpenCV and the author's original MP4 files.
- The environment's GPU/CUDA compatibility and the GitHub Actions workflow on
  GitHub (the test workflow is provided but has not been run there).
- Exact output equivalence with the original run: fixes to repeated-frame
  sampling and numerical implementation can affect scores.

## Notes on differences from the supplied notebook

- The default `hybrid` pooling now names the original active class-specific
  aggregation explicitly. Three other selectable pooling modes are supported.
- Frame decoding preserves repeated sample indices in both backends.
- Minibatches are transferred to the model device separately.
- File and directory inputs are portable and CSV output is written atomically.
- The output column formerly named `top_probability` is now `top_score`.
- Plots use classification output instead of manually specified values.
- The separate, manually entered location chart was not kept as an experimental
  result: the provided classifier has no location classification prompt
  configuration. Custom prompts can be supplied for future location analysis.
- No research videos, model checkpoints, cached output, inferred performance
  claims or license decision are included.
