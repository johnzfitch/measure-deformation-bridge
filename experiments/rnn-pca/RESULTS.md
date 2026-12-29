# The principal components of a recurrent network: results

Run on 25 December 2026 on a CPU, as planned in [DESIGN.md](DESIGN.md). Twelve networks were trained: a simple recurrent network and an LSTM, each on two tasks, each from three random starts. The appendix that the design quotes is *Elman PCA Prediction* in *The Measure Deformation Bridge*.

**The prediction fails in all twelve networks**, before training and after it, in both measures.

The networks did learn. The loss per symbol, on new sequences:

| Network | Task | before | after |
|---|---|---|---|
| simple | grammar | 3.20 to 3.21 | 1.78 |
| simple | letters | 3.35 | 1.81 to 1.82 |
| LSTM | grammar | 3.17 to 3.18 | 1.76 |
| LSTM | letters | 3.33 | 1.80 to 1.83 |

## 1. PCA of the hidden states

The first three ratios of the eigenvalues, as means over the three starts. The prediction is 0.17, 0.025, 0.003 from the symbol, or 0.26, 0.061, 0.013 from the bounded interval.

| Network | Task | trained: λ2/λ1, λ3/λ1, λ4/λ1 | untrained |
|---|---|---|---|
| simple | grammar | 0.70, 0.35, 0.26 | 0.91, 0.79, 0.66 |
| simple | letters | 0.70, 0.43, 0.24 | 0.91, 0.82, 0.75 |
| LSTM | grammar | 0.48, 0.37, 0.27 | 0.76, 0.54, 0.47 |
| LSTM | letters | 0.63, 0.49, 0.29 | 0.75, 0.66, 0.54 |

Training makes the decay steeper, but λ4/λ1 is still about 0.25 where at most 0.013 is predicted. On the first 20 eigenvalues of the trained networks a power law has the larger R² in 10 of the 12. For letters the difference is clear (0.99 against 0.84 to 0.87). For the grammar it is small (0.96 to 0.97 against 0.94 to 0.96).

## 2. The autocorrelation in time, with the measure dt/t

| Network | Task | trained: λ2/λ1, λ3/λ1, λ4/λ1 | untrained |
|---|---|---|---|
| simple | grammar | 0.83, 0.74, 0.56 | 0.86, 0.81, 0.76 |
| simple | letters | 0.79, 0.51, 0.37 | 0.89, 0.85, 0.80 |
| LSTM | grammar | 0.20, 0.19, 0.18 | 0.31, 0.19, 0.15 |
| LSTM | letters | 0.33, 0.31, 0.27 | 0.28, 0.18, 0.13 |

A power law has the larger R² in all 12 trained networks.

## Why it fails (`correlation.py`, added after the run)

The prediction assumes that the symbol governs the autocorrelation. Then the correlation of the states at the steps s and t depends on the ratio s/t alone, and at the ratio 2 it is 0.92. The trained networks do something else. At the steps s and 2s, for s = 8, 16, 32 and 50, the correlation is at most 0.083 in absolute value. Between states 1 to 5 steps apart it is at most 0.18, at 10 steps at most 0.06, and at 20 steps at most 0.006. So it depends on the distance, and it is short. States that are almost uncorrelated give, with the measure dt/t, eigenvalues that fall like 1/n. This comes from the measure and not from the network.

Before training the simple networks and the LSTMs remember a little longer: the largest correlation is 0.84 at one step, 0.24 at 10 and 0.06 at 20.

## What is not settled here

The networks are small, and both tasks need little memory. A task with long dependencies could give another autocorrelation.

## Files

`run.py` trains and saves, `analyze.py` gives `results/results.json`, `correlation.py` gives `results/correlation.json`. `results/*.npz` has for each network the first and last weights, the loss of every step, the test sequences, the eigenvalues and the matrices C.
