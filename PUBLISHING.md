# Publishing the repository

Suggested repository name: `CLIP-Video-Incident-Classification`

Suggested description:

> A zero-shot video classification framework using OpenCLIP for public-space incident recognition, featuring uniform frame sampling, prompt ensembling, temporal pooling and batch inference.

Suggested GitHub topics: `openclip`, `zero-shot-classification`, `computer-vision`,
`video-classification`, `pytorch`, `jupyter-notebook`.

## Before making the repository public

- Review the code, authorship and your right to release the research software,
  including any institutional or collaborator requirements.
- Choose a software license only if you have permission to grant it. No
  license has been assigned by this package.
- Run the notebook or CLI on a small authorized video dataset in your working
  PyTorch/OpenCLIP environment and review the produced CSV and plots.
- Replace illustrative results with verified experimental results only if
  you have permission to share them; clearly label them.
- Review any files you deliberately add. Do not commit model weights, private
  datasets, credentials, local paths, or research results without review.
- Add a verified paper link, DOI, repository URL and contributor information
  to the README and citation metadata when available.

## Recommended Git workflow

Extract the ZIP and open a terminal in the extracted
`clip-video-incident-classification` folder. Create an empty repository on
GitHub with your chosen name (do not initialize it with a README or license
if you want to push this existing project as-is).

Review the files and run the following commands, replacing YOUR_USERNAME
with your actual GitHub account name:

```bash
git init
git add .
git status
git commit -m "Initial release of OpenCLIP video classification framework"
git branch -M main
git remote add origin https://github.com/YOUR_USERNAME/CLIP-Video-Incident-Classification.git
git push -u origin main
```

Use your normal GitHub authentication method; do not store credentials in
the notebook or repository. After pushing, confirm the README renders, the
notebook preview opens, and the lightweight test workflow runs successfully.
