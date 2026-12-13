# 002 — Probability Rivers

A conditional neural velocity field transforms a two-dimensional standard Gaussian into three synthetic target distributions: two noisy spiral arms, three noisy concentric rings, and eight noisy radial clusters.

## Method

Draw independent source and target samples and uniform t in [0,1]. Regress x1 - x0 using the straight interpolant xt = (1-t)x0 + tx1. A three-class one-hot condition selects the target. The learned marginal velocity is integrated using the explicit midpoint method. The artwork embeds every computed path into (x,y,t). Finite differences approximate divergence; along the ODE, log density changes by minus divergence. The density and log-area estimates are approximate model quantities.

The reported sliced W1 compares independent held-out generated and target samples in 128 fixed directions. The initial Gaussian and independent target-target comparison provide context. The latter is a sampling reference, not a strict lower bound. The 64-versus-128-step endpoint difference measures sensitivity to ODE discretization, not true transport error.

## Reproduce

Requires PyTorch and NumPy. On the repository root, using your local environment:

```bash
python artworks/002-probability-rivers/train.py --device auto --out output-rivers
cp output-rivers/{spiral,rings,petals}.json.gz docs/works/002/
cp output-rivers/{summary.json,cover.svg} docs/works/002/
python -m http.server 8000 --directory docs
```

The default training steps, seed, particle count and integration grid are in the source. The checkpoint stays local. No dataset download or custom GitHub Actions workflow is needed. Public files contain quantized synthetic particle positions, estimated log densities and independent target references. Cover SVG is generated from the actual spiral model trajectories.

## References

- Lipman et al., [Flow Matching for Generative Modeling](https://arxiv.org/abs/2210.02747), ICLR 2023.
- Lipman et al., [Flow Matching Guide and Code](https://arxiv.org/abs/2412.06264), 2024.
