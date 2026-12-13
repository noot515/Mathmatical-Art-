# Mathematical Art

A gallery of computational mathematical artworks.

## 001 — Variational Landscape

A two-dimensional variational autoencoder learns MNIST image probabilities. A regular latent grid is decoded into 784 dimensions, projected with PCA into three, and triangulated without changing grid connectivity. Colors encode the approximate local decoder area expansion (or a selected alternative). The cover is a conceptual editorial illustration; the interactive exhibit uses only the verified training export.

- [Gallery source](docs/)
- [Exhibit and training code](artworks/001-variational-landscape/)
- [GitHub Pages settings](https://github.com/noot515/Mathmatical-Art-/settings/pages)

## 002 — Probability Rivers

A conditional flow-matching network transports Gaussian noise into three synthetic distributions. Time forms the third dimension of the particle sculptures. [Exhibit and training instructions](artworks/002-probability-rivers/).

## Reproduce exhibit 001

With Python 3.10+, PyTorch and NumPy installed (use NVIDIA's compatible PyTorch build on Jetson):

```sh
python artworks/001-variational-landscape/train.py --device auto --epochs 8 --out output
cp output/manifold.json.gz docs/works/001/
cp output/summary.json docs/works/001/
python -m http.server 8000 --directory docs
```

Open http://localhost:8000. Use a modern browser supporting Canvas and DecompressionStream. The gallery uses no external JavaScript dependencies. The exported checkpoint stays local; the public file contains projected geometry, metric values and quantized decoder means.

## Publish

In Settings → Pages, choose Deploy from a branch, then main and /docs, and Save. Training and export run on the Jetson (or another local machine); no custom Actions workflow is used. Commit and push the intended exhibit's exported web assets, source and metadata; keep model checkpoints local. Expected URL: https://noot515.github.io/Mathmatical-Art-/ (availability depends on repository Pages settings).

## Add a new artwork

Place the generator and documentation in artworks/NNN-name/, web assets in docs/works/NNN/, and link the new exhibit from docs/index.html. Keep empirical data provenance explicit.