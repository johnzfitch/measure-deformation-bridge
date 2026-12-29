"""usage: analyze.py DATADIR OUT.json      (reads only the files that run.py wrote; criteria in DESIGN.md)"""
import sys, glob, json, os, numpy as np
P = np.array([[.17, .025, .003], [.26, .061, .013]]); n = np.arange(1, 21); R = {}
def r2(x, y): c = np.polyfit(x, y, 1); return 1 - ((y - np.polyval(c, x)) ** 2).sum() / ((y - y.mean()) ** 2).sum()
for f in sorted(glob.glob(sys.argv[1] + '/*.npz')):
    z = np.load(f); o = dict(test_loss=[float(z['testloss_before']), float(z['testloss_after'])])
    for k in ('pca', 'time'):
        for t in ('before', 'after'):
            e = z[f'{k}_{t}'][:20]; q = e[1:4] / e[0]; a, b = r2(n, np.log(e)), r2(np.log(n), np.log(e))
            near = any(((q <= 2 * p) & (q >= p / 2)).all() for p in P)
            o[f'{k}_{t}'] = dict(ratios=q.round(4).tolist(), R2_exponential=round(a, 3), R2_power=round(b, 3), ratios_near_prediction=bool(near), holds=bool(near and a > b), share_of_first_ten=round(float(e[:10].sum() / z[f'{k}_{t}'].sum()), 3))
    R[os.path.basename(f)[:-4]] = o
json.dump(R, open(sys.argv[2], 'w'), indent=1)
for k, o in R.items(): print(k, *[(t, o[t]['ratios'], o[t]['R2_exponential'], o[t]['R2_power'], o[t]['holds']) for t in ('pca_before', 'pca_after', 'time_before', 'time_after')], sep='\n   ')
