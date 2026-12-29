# Scripts for "The Measure Deformation Bridge"

## `bridge_tables.py`

Computes every number that the paper prints for the operators: the table of Appendix A,
the order of the eigenvalues at 21 values of alpha, the identity Op. 3 = D T_PT D, the
overlaps with cosines and with Robin eigenfunctions, the ratios `C_n` at `L = 30`,
Remark 4.5, the observation after Proposition 4.7 on 12 pairs `(k, L)`, Remark 4.8,
Corollary 4.9, the symbol values and the numbers of Section 5, and the ratios of Appendix B.
Part 9 checks the statements of Section 6.1 on the RoPE factor `exp(i Omega z)`.
Part 10 computes the value 0.987 of the spectral profile test of Appendix D.

Run: `python3 bridge_tables.py > bridge_tables.txt` (numpy and scipy, a few seconds).

The eigenvalues come from a Nystrom matrix on Gauss-Legendre nodes. Part 0 compares 200
nodes with 300 nodes; the first five eigenvalues agree to `1e-14` (relative).

`bridge_tables.txt` is the output of the run of 27 December 2026. All values agree with
the paper.

## `original/`

The author's programs, copied unchanged on 27 December 2026 from the repository
`big-math-bigger-models` (commit 28e6076): the first five from
`papers/shadow-series/shadow_bridge_complete/`, the last two from `experiments/scripts/`.

| file | what it gives for the paper |
|---|---|
| `path_d_analysis.py` | the table of Appendix A (`N = 600`), the order at 21 values of alpha, the fidelities at `lambda = 0.1` |
| `compute_new.py` | a check of the reflection of Proposition 4.6, Remark 4.5 (deviation from log-linearity), the gap ratios of Section 4.2, Remark 4.8 |
| `operator_analysis.py` | the overlaps of Appendix A, the identity Op. 3 = D T_PT D, `C_n` at `L = 30` |
| `operator_analysis_v2.py` | the same operators with `N = 800`, Path A and Path B of Section 3 |
| `deep_results.py` | working notes for Sections 6, 9 and 10, and the predicted ratios of Appendix B |
| `harmonicity_colab.py` | the program that fits the Pythia-2.8B values of Appendix D; needs a GPU; its output `harmonicity_results.json` is not kept |
| `run_harmonicity_test.py` | the same tests for a larger GPU and a larger model; no number of the paper comes from it |

The first five were run again here on 27 December 2026 (CPU, numpy and scipy). Each ended
without an error; `<name>.txt` is its output. They build their matrices in Python loops, so
they are slow: on the shared machine they took 389 s (`path_d_analysis`), 1822 s
(`compute_new`), 179 s (`operator_analysis`), 421 s (`operator_analysis_v2`) and 1 s
(`deep_results`). Their values agree with the paper in all printed digits: the table of
Appendix A, the order at 21 values of alpha, the deviations of Remark 4.5 (5.7% for mode 0,
0.39% and 0.53% for modes 2 and 3; mode 4 is in `bridge_tables.py` only), the overlaps
0.991, 0.998, 0.990, 0.985, 0.960, the error 2.6e-16 of the bridge identity, `C_n = 0.977, 0.939, 0.913, 0.898, 0.892` at `L = 30`, and the ratios 0.17, 0.025,
0.003 of Appendix B. Some lines of these outputs are superseded inside the programs
themselves (for example the first try at Op. 1 in `operator_analysis.py`, and the
normalization of `C_0` in `operator_analysis_v2.py`); no number of the paper comes from
those lines.

The two programs for language models were not run: they need a GPU and several gigabytes
of model weights.

Not here, because they are in none of the author's repositories: the program, the data and
the outputs of the synthetic litmus tests of Appendix D (values 1.000, 84%, 98.7% and 58.9%),
and the output of the Pythia-2.8B run (27% and 0.96).
