# The principal components of a recurrent network: design

Written on 25 December 2026, before the first run.

**Claim.** *The Measure Deformation Bridge*, Appendix C: if the spectral symbol governs the autocorrelation of the hidden states of a recurrent network, then the eigenvalues of a principal component analysis (PCA) of these states have the ratios 0.17, 0.025, 0.003 to the first one (from the symbol at k = 3/2, L = log 100), or 0.26, 0.061, 0.013 (from the bounded interval). "Polynomial decay falsifies the prediction. It can be tested on any RNN."

**Models.** A simple recurrent network (tanh, as Elman's) and an LSTM, 128 hidden units, next-symbol prediction, Adam with step 0.002, 1500 steps of 64 sequences of 100 symbols (100 since L = log 100). Three seeds each.

**Tasks.** (a) Elman's grammar of 1991: 24 words, agreement in number, verbs with and without an object, relative clauses. (b) Text of the Brown corpus as characters: 26 letters, space and period.

**Measured on 512 new sequences, before and after training.**
1. The eigenvalues of the covariance of all hidden states (512 x 100 states). This is PCA in the usual sense.
2. The eigenvalues of the autocorrelation in time, C(s,t) = mean of the inner product of the centered h_s and h_t, with the weight 1/sqrt(st). This is the measure dt/t of the recency axis u = log t, on which the symbol lives.

**Criteria.** For each of 1 and 2, on the first 20 eigenvalues: fit log λ_n by a line in n (exponential) and by a line in log n (power law). The prediction fails for a network if the power law has the larger R², or if λ_2/λ_1, λ_3/λ_1 or λ_4/λ_1 is more than twice, or less than half, both predicted values. It holds if it passes both for all three seeds. The untrained networks are the control: what they show too is not learned.

**Kept.** All final and initial weights, the loss of every step, the test sequences, all eigenvalues and the matrices C. The hidden states of the test sequences (26 MB for each network and time) are not kept. `run.py` computes them again from the weights in seconds.
