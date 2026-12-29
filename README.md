# The Measure Deformation Bridge

*Resolving the bounded-interval operator problem for spectral memory, with applications to positional encoding, attention classification, and the 60-year lineage of the spectral hierarchy*

John Zachary Fitch (zack@internetuniverse.org) · ORCID [0009-0007-7953-1531](https://orcid.org/0009-0007-7953-1531)

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25740919.svg)](https://doi.org/10.5281/zenodo.25740919)

**DOI:** [10.5281/zenodo.25740919](https://doi.org/10.5281/zenodo.25740919) (all versions; resolves to the latest). Release `v1.0.0` is archived as [10.5281/zenodo.25740920](https://doi.org/10.5281/zenodo.25740920).

The paper is [`05-measure-deformation-bridge.pdf`](05-measure-deformation-bridge.pdf), 26 pages. This repository also has the LaTeX source and the code.

## Abstract

The paper series “Every Context Casts a Shadow” puts past sessions with a language model on a line by recency and reconstructs their content with a fixed kernel. The kernel splits the history into modes, and its eigenvalues determine how well each mode is kept. The implementation and the theory of the series use different operators on bounded intervals. We connect the two by a one-parameter family {T<sub>α</sub>}<sub>α ∈ [0, 1]</sub>, in which the same convolution kernel (2cosh((t−s)/2))<sup>−k</sup> acts on L<sup>2</sup>([a, b], e<sup>−αt</sup>dt). At α = 0 this is the operator of the implementation, and at α = 1 it is the operator of the theory. The fidelity hierarchy, in which mode 0 is kept best, then mode 1, and so on, is preserved at every α, because the kernel is strictly totally positive for every weight k &gt; 0.

The construction connects to further structure. The symbol of the kernel, |Γ(k/2+iξ)|<sup>2</sup>/Γ(k), is, up to a constant factor, the spectral density of the dilation subgroup in the lowest-weight vector of the weight-k discrete series. Each frequency of RoPE positional encoding gives an inner function on ℍ. For a signal that is the product of these inner functions and an outer function, the inner–outer factorization gives a reading of the x-coordinate as position. Whether RoPE leads to modular structure stays open. For approximately harmonic residual streams the maximum principle puts the largest activations at one of the two ends of the context, the beginning or the current token. We give a condition under which it is the beginning, where attention sinks are seen. Bargmann’s classification of SL(2, ℝ) representations suggests a classification of attention heads into three types. The gap (k−1)<sup>2</sup>/4 is the continuous threshold of the weight-k Laplacian. The shadow pipeline is a Galerkin method, and under m-fold Sobolev regularity its truncation error improves from O(r<sup>−4</sup>) to O(r<sup>−4m</sup>).

Each of these connects to a classical result, by Mehler (1881), Euler (1730), Bargmann (1947), Harish-Chandra (1958), Selberg (1965), Beurling (1949), Evans (1998) or Aubin (1972). In the spectral hierarchy the subject comes first, then the direction, then the detail. This order gives a common reading of six decades of neural network results, from Rosenblatt (1962) through the forget gate of the LSTM (2000) to attention (2015). Two predictions about networks were measured, and both fail: the residual streams of three small language models do not become harmonic with depth, and the principal components of twelve recurrent networks do not follow the symbol.

## Files

| Path | What it is |
|---|---|
| `05-measure-deformation-bridge.pdf` | the paper |
| `05-measure-deformation-bridge.tex` | its LaTeX source |
| `05-spectral-foundations-supplement.pdf` | the supplement, *Spectral Foundations of the Bridge Theorem* |
| `05-spectral-foundations-supplement.tex` | its LaTeX source |
| `code/` | the programs, with their stored outputs |
| `experiments/` | the measurements on trained models: plan, programs, results |
| `shadow-series.sty` | macros of the source |
| `shadow_series.bib` | the bibliography |

## Running the programs

`python code/bridge_tables.py` (numpy and scipy, a few seconds). [`code/README.md`](code/README.md) lists the other programs. `experiments/rnn-pca/` has the measurement on twelve recurrent networks; its `DESIGN.md` was written before the runs and `RESULTS.md` has the results.

## Lean proofs

Results of this paper are proved in Lean 4 with Mathlib, in [`lean/MeasureDeformation`](https://github.com/johnzfitch/lean-proofs/tree/main/lean/MeasureDeformation) of the repository [`lean-proofs`](https://github.com/johnzfitch/lean-proofs). The `README.md` there says which statements are proved, where the formal statement differs from the paper, and what is not formalized.

## The source

The LaTeX source uses Etch & Sketch, my own LaTeX style, which is not public. So the PDF in this repository is the reference copy, and the source is here to be read.

## Use of AI

The paper says in its text what language models did in this work.

## License

The paper, its figures, the stored outputs and the data are licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/); the code is under the MIT License. See [`LICENSE`](LICENSE).
