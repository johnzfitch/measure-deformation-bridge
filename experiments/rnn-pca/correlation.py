"""usage: correlation.py DATADIR OUT.json     (added after the run: how the states at two steps s and t are correlated, from the matrices C of run.py)"""
import sys, glob, os, json, numpy as np
R = {}; LAGS = (1, 2, 3, 5, 10, 20); S = (4, 8, 16, 32, 50)
for f in sorted(glob.glob(sys.argv[1] + '/*.npz')):
    z = np.load(f); R[os.path.basename(f)[:-4]] = o = {}
    for t in ('before', 'after'):
        C = z['C_' + t]; d = np.sqrt(np.diag(C)); r = C / d[:, None] / d
        o[t] = dict(at_lag={k: round(float(np.mean([r[s, s + k] for s in range(20, 100 - k)])), 3) for k in LAGS},
                    at_ratio_2={s: round(float(r[s - 1, 2 * s - 1]), 3) for s in S})
json.dump(R, open(sys.argv[2], 'w'), indent=1); k = 1.5
print('kernel (cosh(log(s/t)/2))^(-3/2) at ratio 2:', round(float(np.cosh(np.log(2) / 2) ** -k), 3))
for n, o in R.items(): print(n, 'after training, by lag', o['after']['at_lag'], 'steps s and 2s', o['after']['at_ratio_2'])
for t in ('before', 'after'):
    a = np.array([[o[t]['at_ratio_2'][s] for s in S if s > 4] for o in R.values()]); b = np.array([[o[t]['at_lag'][q] for q in LAGS] for o in R.values()]); print(t, 'largest |r| at ratio 2, s >= 8:', abs(a).max(), '; by lag:', dict(zip(LAGS, abs(b).max(0))))
