"""usage: run.py BROWN.zip OUTDIR p/n     (trains the networks number p, p+n, ...; design in DESIGN.md)"""
import sys, os, re, json, zipfile, numpy as np, jax, jax.numpy as jnp
Z, OUT, part = sys.argv[1:4]; p, n = map(int, part.split('/')); os.makedirs(OUT, exist_ok=True); H, T, B, STEPS = 128, 100, 64, 1500
# ---- Elman 1991
SG, PL = ['boy', 'girl', 'cat', 'dog'], ['boys', 'girls', 'cats', 'dogs']; NAMES = ['John', 'Mary']
VERB = dict(chase=1, feed=1, see=.5, hear=.5, walk=0, live=0)
WORDS = SG + PL + NAMES + list(VERB) + [v + 's' for v in VERB] + ['who', '.']; W = {w: i for i, w in enumerate(WORDS)}
def verb(r, sg): v = list(VERB)[r.integers(6)]; return v + 's' * sg, r.random() < VERB[v]
def np_(r, d):
    k = r.random()
    if k < .2: return [NAMES[r.integers(2)]], True
    sg = bool(r.integers(2)); o = [(SG if sg else PL)[r.integers(4)]]
    if d < 3 and r.random() < .35:
        if r.random() < .5: o += ['who'] + vp(r, sg, d + 1)                                       # who VP
        else:                                                                                     # who NP V, the head is the object
            s, sg2 = np_(r, d + 1); v = ['chase', 'feed', 'see', 'hear'][r.integers(4)]; o += ['who'] + s + [v + 's' * sg2]
    return o, sg
def vp(r, sg, d): v, obj = verb(r, sg); return [v] + (np_(r, d)[0] if obj else [])
def grammar(r, m):
    o = []
    while len(o) < m: s, sg = np_(r, 0); o += s + vp(r, sg, 0) + ['.']
    return np.array([W[w] for w in o[:m]])
def brown():
    z = zipfile.ZipFile(Z); t = ' '.join(re.sub(r'/\S+', '', z.read(f).decode('latin1')) for f in sorted(z.namelist()) if re.search(r'/c[a-r]\d\d$', f))
    t = re.sub(r'[^a-z. ]+', ' ', t.lower()); t = re.sub(r' +', ' ', t); return np.array([26 if c == ' ' else 27 if c == '.' else ord(c) - 97 for c in t])
def data(task):
    x = grammar(np.random.default_rng(91), 1_200_000) if task == 'grammar' else brown(); c = int(.9 * len(x)); return x[:c], x[c:]
def windows(x, r, m): i = r.integers(0, len(x) - T - 1, m); return np.stack([x[j:j + T + 1] for j in i])
# ---- networks
def init(kind, V, seed):
    r = np.random.default_rng(seed); g = 1 if kind == 'srn' else 4; q = np.concatenate([np.linalg.qr(r.standard_normal((H, H)))[0] for _ in range(g)], 1)
    b = np.zeros(g * H); b[H:2 * H] = 1.0 if g == 4 else 0
    return dict(U=jnp.array(r.standard_normal((V, g * H)) / np.sqrt(H)), R=jnp.array(q), b=jnp.array(b), O=jnp.array(r.standard_normal((H, V)) / np.sqrt(H)), c=jnp.zeros(V))
def states(w, x, kind):
    def srn(s, i): h = jnp.tanh(w['U'][i] + s[0] @ w['R'] + w['b']); return (h, s[1]), h
    def lstm(s, i):
        a = w['U'][i] + s[0] @ w['R'] + w['b']; f, g, o, z = a[:, H:2 * H], a[:, :H], a[:, 2 * H:3 * H], a[:, 3 * H:]
        c = jax.nn.sigmoid(f) * s[1] + jax.nn.sigmoid(g) * jnp.tanh(z); h = jax.nn.sigmoid(o) * jnp.tanh(c); return (h, c), h
    z = jnp.zeros((x.shape[0], H)); return jax.lax.scan(srn if kind == 'srn' else lstm, (z, z), x.T)[1]            # T, batch, H
def loss(w, x, kind): lp = jax.nn.log_softmax(states(w, x[:, :-1], kind) @ w['O'] + w['c']); return -jnp.take_along_axis(lp, x[:, 1:].T[..., None], -1).mean()
def measure(w, x, kind):
    h = np.asarray(states(w, jnp.array(x[:, :-1]), kind), np.float64); f = h.reshape(-1, H); f = f - f.mean(0); e = np.linalg.eigvalsh(f.T @ f / len(f))[::-1]
    g = h - h.reshape(-1, H).mean(0); C = np.einsum('sbi,tbi->st', g, g) / h.shape[1]; d = 1 / np.sqrt(np.arange(1, T + 1)); return e, C, np.linalg.eigvalsh(C * d[:, None] * d)[::-1]
runs = [(k, t, s) for t in ('grammar', 'brown') for s in range(3) for k in ('srn', 'lstm')]
for j in range(p, len(runs), n):
    kind, task, seed = runs[j]; name = f'{OUT}/{kind}-{task}-{seed}.npz'
    if os.path.exists(name): continue
    tr, te = data(task); V = 24 if task == 'grammar' else 28; w0 = w = init(kind, V, seed); r = np.random.default_rng(100 + seed); xt = windows(te, np.random.default_rng(5), 512)
    m = v = jax.tree.map(jnp.zeros_like, w)
    @jax.jit
    def step(w, m, v, x, i):
        l, g = jax.value_and_grad(loss)(w, x, kind); a = jnp.minimum(1, 1 / jnp.sqrt(sum((q ** 2).sum() for q in jax.tree.leaves(g)))); g = jax.tree.map(lambda q: q * a, g)
        m = jax.tree.map(lambda a, b: .9 * a + .1 * b, m, g); v = jax.tree.map(lambda a, b: .999 * a + .001 * b * b, v, g)
        return jax.tree.map(lambda q, a, b: q - .002 * (a / (1 - .9 ** i)) / (jnp.sqrt(b / (1 - .999 ** i)) + 1e-8), w, m, v), m, v, l
    L = []
    for i in range(1, STEPS + 1): w, m, v, l = step(w, m, v, jnp.array(windows(tr, r, B)), i); L.append(float(l))
    o = {}
    for tag, q in (('before', w0), ('after', w)): e, C, a = measure(q, xt, kind); o.update({f'pca_{tag}': e, f'C_{tag}': C, f'time_{tag}': a, f'testloss_{tag}': float(loss(q, jnp.array(xt), kind)), **{f'{k}_{tag}': np.asarray(u) for k, u in q.items()}})
    np.savez_compressed(name + '.tmp.npz', train_loss=np.array(L), test_sequences=xt.astype('i1'), **o); os.replace(name + '.tmp.npz', name)
    print(name, round(np.mean(L[-50:]), 3), round(o['testloss_before'], 3), round(o['testloss_after'], 3), (o['pca_after'][1:4] / o['pca_after'][0]).round(3), (o['time_after'][1:4] / o['time_after'][0]).round(3), flush=True)
