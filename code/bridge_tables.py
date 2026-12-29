"""The numbers that the paper The Measure Deformation Bridge prints about its operators.

Run:   python3 bridge_tables.py            (numpy and scipy, a few seconds)
Out:   the text on the screen, kept in bridge_tables.txt.

Family:  T_alpha has the kernel (2 cosh((t-s)/2))^(-k) on L2([-L, 0], exp(-alpha t) dt).
         On L2(dt) it is D T_0 D with D = multiplication by exp(-alpha t / 2).
         alpha = 0 is the operator of the implementation (Op. 2, T_PT), and alpha = 1 has the
         eigenvalues of the operator of the theory (Op. 1, T_K; Op. 3 on L2(dt)).
Method:  Gauss-Legendre quadrature with q nodes (Nystrom).  The kernel is analytic, so the
         eigenvalues converge fast in q; part 0 compares q = 200 with q = 300.
"""
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")      # small matrices: one thread is faster

import numpy as np
from scipy.special import gamma

K, L = 1.5, 4.605
np.set_printoptions(precision=4, suppress=True, linewidth=140)


def grid(L, q=200):
    x, w = np.polynomial.legendre.leggauss(q)
    return (x - 1) * L / 2, w * L / 2


def family(alpha, k=K, L=L, q=200, vectors=True):
    """eigenvalues (decreasing) and eigenfunctions (columns, orthonormal in L2(dt)) of D T_0 D"""
    t, w = grid(L, q)
    d = np.exp(-alpha * t / 2)
    ker = (2 * np.cosh((t[:, None] - t[None, :]) / 2)) ** (-k)
    root = np.sqrt(w)
    mat = (root * d)[:, None] * ker * (root * d)[None, :]
    if not vectors:
        return np.sort(np.linalg.eigvalsh(mat))[::-1], None, t, w
    ev, U = np.linalg.eigh(mat)
    order = np.argsort(ev)[::-1]
    return ev[order], U[:, order] / root[:, None], t, w


def symbol(xi, k=K):
    return np.abs(gamma(k / 2 + 1j * xi)) ** 2 / gamma(k)


def cosine(v1, v2, w):
    return abs(np.sum(w * v1 * v2)) / np.sqrt(np.sum(w * v1 * v1) * np.sum(w * v2 * v2))


def head(s):
    print("\n" + s + "\n" + "-" * len(s))


head("0. Accuracy: largest relative change of sigma_0..sigma_4 between q = 200 and q = 300 nodes")
for alpha in (0.0, 0.5, 1.0):
    a, b = family(alpha)[0][:5], family(alpha, q=300)[0][:5]
    print(f"alpha = {alpha}: {np.max(np.abs(a / b - 1)):.1e}")

head("1. Appendix A, the table: k = 3/2, L = 4.605")
print("alpha  sigma_0   sigma_1   sigma_2   sigma_3   sigma_4   sigma_0/sigma_1  sigma_1/sigma_2")
S = {}
for alpha in (0.0, 0.2, 0.3, 0.5, 0.8, 1.0):
    s = family(alpha)[0]
    S[alpha] = s
    print(f"{alpha:<5}  {s[0]:<8.4f}  {s[1]:<8.4f}  {s[2]:<8.5f}  {s[3]:<8.5f}  {s[4]:<8.5f}  {s[0] / s[1]:<15.4f}  {s[1] / s[2]:.4f}")
print("Section 2: sigma_n(1)/sigma_n(0), n = 0..4:", S[1.0][:5] / S[0.0][:5])
lam = 0.1
print("Corollary 4.3: F_1 at lambda = 0.1 for T_PT and T_K:", round(S[0.0][1] / (S[0.0][1] + lam), 4), round(S[1.0][1] / (S[1.0][1] + lam), 4))

head("2. Appendix A: the order at 21 values of alpha, and the identity Op. 3 = D T_PT D")
ok = all((lambda s: np.all(np.diff(s[:12]) < 0) and s[11] > 0)(family(al, vectors=False)[0]) for al in np.linspace(0, 1, 21))
print("sigma_0 > ... > sigma_11 > 0 at alpha = 0, 0.05, ..., 1:", ok)
t, w = grid(L)
T3 = np.exp(-(t[:, None] + t[None, :]) / 2) * (2 * np.cosh((t[:, None] - t[None, :]) / 2)) ** (-K)
DTD = np.exp(-t / 2)[:, None] * (2 * np.cosh((t[:, None] - t[None, :]) / 2)) ** (-K) * np.exp(-t / 2)[None, :]
print("norm(T_3 - D T_PT D)/norm(T_3) on the grid:", np.linalg.norm(T3 - DTD) / np.linalg.norm(T3))
y = np.exp(t)
TK = (y[:, None] + y[None, :]) ** (-K) * (y[:, None] * y[None, :]) ** ((K - 1) / 2)
print("norm(U T_K U^-1 - T_3)/norm(T_3), where U T_K U^-1 has the kernel (y+y')^-k (y y')^((k-1)/2):",
      np.linalg.norm(TK - T3) / np.linalg.norm(T3))

head("3. Appendix A and Section 3.1: eigenfunctions of T_PT against cosines and Robin eigenfunctions")
ev, U, t, w = family(0.0)
kap = (K - 1) / 2
cosov, robov = [], []
for n in range(6):
    xi = n * np.pi / L
    c = np.cos(xi * (t + L))
    r = np.exp(kap * t) if n == 0 else np.cos(xi * (t + L)) + kap / xi * np.sin(xi * (t + L))
    cosov.append(cosine(U[:, n], c, w))
    robov.append(cosine(U[:, n], r, w))
print("with cos(n pi (t-a)/L), n = 0..5:      ", np.array(cosov))
print("with the Robin eigenfunctions, n = 0..5:", np.array(robov))

head("4. Appendix A: C_n = sigma_n(0) / symbol(n pi / L) at L = 30")
s30 = family(0.0, L=30.0, q=500)[0]
print(np.array([s30[n] / symbol(n * np.pi / 30.0) for n in range(5)]))

head("5. Remark 4.5: geometric interpolation")
al = np.linspace(0, 1, 41)
logs = np.array([np.log(family(a_, vectors=False)[0][:5]) for a_ in al])
lin = (1 - al)[:, None] * logs[0] + al[:, None] * logs[-1]
print("largest |log sigma_n(alpha) - linear| / |log sigma_n(1) - log sigma_n(0)|, n = 0..4:",
      np.max(np.abs(logs - lin), axis=0) / np.abs(logs[-1] - logs[0]))
print("mode 2: geometric mean", round(float(np.sqrt(S[0.0][2] * S[1.0][2])), 4), " sigma_2(1/2) =", round(S[0.5][2], 4))
print("mode 0: geometric mean", round(float(np.sqrt(S[0.0][0] * S[1.0][0])), 4), " sigma_0(1/2) =", round(S[0.5][0], 4))

head("6. Observation after Proposition 4.7, Remark 4.8 and Corollary 4.9")
mono = True
for k in (1.1, 1.5, 2.5, 4.0):
    for LL in (1.0, 4.6, 10.0):
        rho = [(lambda s: s[0] / s[1])(family(a_, k=k, L=LL, q=120, vectors=False)[0]) for a_ in np.linspace(0, 1, 21)]
        mono = mono and bool(np.all(np.diff(rho) > 0))
print("sigma_0/sigma_1 strictly increasing on alpha = 0, 0.05, ..., 1 for all 12 pairs (k, L):", mono)
r0, r1 = S[0.0][0] / S[0.0][1], S[1.0][0] / S[1.0][1]
print("gap ratios", round(r0, 4), round(r1, 4), " quotient", round(r1 / r0, 4))
print("sigma_1/sigma_2 at alpha = 0, 0.3, 1:", [round(float(S[a_][1] / S[a_][2]), 4) for a_ in (0.0, 0.3, 1.0)])
f0, f1 = 0.92 + 0.08 * r0, 0.92 + 0.08 * r1
print("F_0/F_1 at matched F_0 = 0.92:", round(f0, 4), round(f1, 4), " quotient", round(f1 / f0, 4))

head("7. Sections 1.2, 1.6 and 5: the symbol, the ground state and the identity mode")
print("symbol at xi = 0, 1, 2:", symbol(np.array([0.0, 1.0, 2.0])))
print("h(0) = Gamma(1/2) Gamma(k-1/2)/Gamma(k) =", gamma(0.5) * gamma(K - 0.5) / gamma(K))
ev, U, t, w = family(0.0)
ker = lambda tt: (2 * np.cosh((tt - t) / 2)) ** (-K)
print("(T_PT g)(t)/g(t) for g = exp((k-1)t/2) at t = -L, -L/2, 0:",
      [round(float(np.sum(w * ker(tt) * np.exp(kap * t)) / np.exp(kap * tt)), 4) for tt in (-L, -L / 2, 0.0)])
print("lambda_1 = V_0 + pi^2/L^2 =", round(kap ** 2 + np.pi ** 2 / L ** 2, 4), "  lambda_3^-2, lambda_3^-4 =",
      round((kap ** 2 + 9 * np.pi ** 2 / L ** 2) ** -2, 4), round((kap ** 2 + 9 * np.pi ** 2 / L ** 2) ** -4, 5))
print("overlap of v_0 with psi_0:", round(cosine(U[:, 0], np.exp(kap * t), w), 4))


def filter_fid(alpha, LL, q=200):
    """<v, T(T+lambda)^-1 v> for v_0 and v_1 of L_k, with T = T_PT (alpha = 0) or T_K (alpha = 1), lambda = 0.1"""
    ev, U, t, w = family(alpha, L=LL, q=q)
    out = []
    for n in (0, 1):
        xi = n * np.pi / LL
        v = np.exp(kap * t) if n == 0 else np.cos(xi * (t + LL)) + kap / xi * np.sin(xi * (t + LL))
        v = v / np.sqrt(np.sum(w * v * v))
        c = (U * w[:, None]).T @ v
        out.append(float(np.sum(ev / (ev + 0.1) * c ** 2)))
    return out


print("filter fidelity of v_0 and v_1 under T_K at L = 4.605:", [round(x, 4) for x in filter_fid(1.0, L)])
for LL in (4.605, 8.0, 8.5, 8.55, 8.6, 9.0):
    a, b = filter_fid(0.0, LL)
    print(f"under T_PT at L = {LL}: v_0 {a:.5f}, v_1 {b:.5f}, v_0 above v_1: {a > b}")

head("8. Appendix B: the predicted ratios")
print("symbol(n pi/L)/symbol(pi/L), n = 2, 3, 4:", symbol(np.array([2, 3, 4]) * np.pi / L) / symbol(np.pi / L))
print("sigma_n/sigma_1, n = 2, 3, 4:           ", S[0.0][2:5] / S[0.0][1])
print("kernel at the ratio 2 against its largest value:", np.cosh(np.log(2) / 2) ** (-K))

head("9. Section 6.1: the RoPE factor theta(z) = exp(i Omega z) has a law of modular type only for translations")
Om = 1.7
theta = lambda z: np.exp(1j * Om * z)
for (a, b, c, d), k in (((2.0, 1.0, 3.0, 2.0), 1.5), ((0.0, -1.0, 1.0, 0.0), 12.0), ((1.0, 0.0, 0.5, 1.0), -4.0)):
    print(f"gamma = ({a} {b}; {c} {d}), k = {k}:  y, |theta(gamma(iy))|, |ciy+d|^k |theta(iy)|:",
          [(yy, round(abs(theta((a * 1j * yy + b) / (c * 1j * yy + d))), 6),
            float(f"{abs(c * 1j * yy + d) ** k * abs(theta(1j * yy)):.3g}")) for yy in (10.0, 100.0, 1000.0)])
z = 0.3 + 0.8j
print("c = 0: gamma z = a^2 z + a b.  theta(gamma z)/theta(z) at two points, for a = 1.3, b = 0.4:",
      [np.round(theta(1.69 * w_ + 0.52) / theta(w_), 4) for w_ in (z, z + 1.0)], "(not constant)")
print("translation z -> z + b, b = 0.4: theta(z + b)/theta(z) at two points and exp(i Omega b):",
      [np.round(theta(w_ + 0.4) / theta(w_), 6) for w_ in (z, z + 1.0)], np.round(np.exp(1j * Om * 0.4), 6))
base, dim = 10000.0, 64
om = lambda l: base ** (-2 * l / dim)
print("dilation z -> base^(-2/d) z takes theta_l to theta_(l+1): largest error for l = 0..30 at z = 0.3 + 0.8i:",
      max(abs(np.exp(1j * om(l) * base ** (-2 / dim) * z) - np.exp(1j * om(l + 1) * z)) for l in range(31)))

head("10. Appendix D: the spectral profile test")


def profile(tt, ww, modes, lam):
    """correlation of log F_n with log symbol(n pi/L) over the first modes"""
    rt = np.sqrt(ww)
    sg = np.sort(np.linalg.eigvalsh(rt[:, None] * (2 * np.cosh((tt[:, None] - tt[None, :]) / 2)) ** (-K) * rt[None, :]))[::-1][:modes]
    return np.corrcoef(np.log(sg / (sg + lam)), np.log(symbol(np.arange(modes) * np.pi / L)))[0, 1]


gauss = grid(L)
midpoint = (np.linspace(-L + L / 1200, -L / 1200, 600), np.full(600, L / 600))
print("correlation of log F_n with log symbol(n pi/L), n = 0..7, lambda = 0.1:")
print(f"  Gauss nodes, q = 200:   {profile(*gauss, 8, 0.1):.4f}")
print(f"  midpoint rule, N = 600: {profile(*midpoint, 8, 0.1):.4f}")
print("other choices (Gauss nodes):")
print("  7 and 9 modes at lambda = 0.1:      ", [round(float(profile(*gauss, m_, 0.1)), 4) for m_ in (7, 9)])
print("  8 modes at lambda = 0.05 and 0.2:   ", [round(float(profile(*gauss, 8, l_)), 4) for l_ in (0.05, 0.2)])
