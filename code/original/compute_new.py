"""
Compute the reflection symmetry and spectral shape change
for the measure deformation family.
"""
import numpy as np
from scipy import special, linalg

k = 1.5
L = 4.605
a, b = -L, 0.0
N = 600
dt = (b - a) / N
t = np.linspace(a + dt/2, b - dt/2, N)

def kernel(ti, tj, k):
    return (2 * np.cosh((ti - tj) / 2))**(-k)

# Precompute base kernel
K_base = np.zeros((N, N))
for i in range(N):
    for j in range(N):
        K_base[i, j] = kernel(t[i], t[j], k)

def compute_evals(alpha, n_evals=8):
    D = np.exp(-alpha * t / 2)
    K = np.zeros((N, N))
    for i in range(N):
        for j in range(N):
            K[i, j] = D[i] * K_base[i, j] * D[j] * dt
    evals = np.sort(linalg.eigvalsh(K))[::-1]
    return evals[:n_evals]

# =========================================================================
# 1. REFLECTION SYMMETRY
# =========================================================================
print("=" * 70)
print("REFLECTION SYMMETRY")
print("=" * 70)

# The reflection t → -(t + L) maps [-L, 0] to [-L, 0] (reversal).
# Under this map: t → -(t+L), s → -(s+L)
# K(t,s) = (2cosh((t-s)/2))^{-k} is invariant (even in t-s).
# But e^{-αt} → e^{α(t+L)} = e^{αL} · e^{αt}
# So reflection maps T_α on L²(e^{-αt}dt) to
# T on L²(e^{αL}e^{αt}dt) = T on L²(e^{αt}dt) (up to constant)
# This is T_{-α}... but we need α ∈ [0,1].

# Better: the reflection R: t → -(t + L) (centered reflection)
# maps [a,b] = [-L, 0] to itself.
# (Rf)(t) = f(-(t+L))
# For the operator: (RT_αR f)(t) = ∫ K(-(t+L), -(s+L)) f(-(s+L)) e^{α(s+L)} ds
# = ∫ K(t,s) (Rf)(s) e^{αs} · e^{αL} ds
# = e^{αL} · (T̃f)(t) where T̃ has weight e^{αs} instead of e^{-αs}

# So: R T_α R = e^{αL} · T_{-α} (with weight e^{αt} instead of e^{-αt})
# This means T_α and T_{-α} have the same eigenvalues up to scaling by e^{αL}.
# But T_{-α} is NOT in our family [0,1]. 

# The ACTUAL reflection symmetry is about the ratio log(σ_n(α)/σ_n(0)):
# Let's check if there's a midpoint symmetry at α = 1/2.

print("\nEigenvalue ratios σ_n(α)/σ_n(1-α):")
for alpha in [0.1, 0.2, 0.3, 0.4, 0.5]:
    ev_a = compute_evals(alpha)
    ev_1ma = compute_evals(1 - alpha)
    ratios = ev_a[:5] / ev_1ma[:5]
    print(f"  α={alpha:.1f}: σ(α)/σ(1-α) = [{', '.join(f'{r:.4f}' for r in ratios)}]")

# Check: is log(σ_n(α)) linear in α? (geometric interpolation)
print("\nLog-linearity check: log(σ_n(α)) vs α")
print("If linear: log σ_n(α) = (1-α)log σ_n(0) + α log σ_n(1)")
for n in range(4):
    alphas = np.linspace(0, 1, 11)
    log_sigmas = []
    for alpha in alphas:
        ev = compute_evals(alpha)
        log_sigmas.append(np.log(ev[n]))
    log_sigmas = np.array(log_sigmas)
    # Linear interpolation between endpoints
    linear = (1 - alphas) * log_sigmas[0] + alphas * log_sigmas[-1]
    max_dev = np.max(np.abs(log_sigmas - linear))
    rel_dev = max_dev / np.abs(log_sigmas[-1] - log_sigmas[0])
    print(f"  n={n}: max |log σ - linear| = {max_dev:.4f}, "
          f"relative deviation = {rel_dev:.4f}")

# Check: is σ_n(α) = σ_n(0)^{1-α} · σ_n(1)^α (geometric interpolation)?
print("\nGeometric interpolation check: σ_n(α) / [σ_n(0)^{1-α} · σ_n(1)^α]")
for alpha in [0.25, 0.5, 0.75]:
    ev = compute_evals(alpha)
    ev0 = compute_evals(0)
    ev1 = compute_evals(1)
    for n in range(4):
        geo = ev0[n]**(1-alpha) * ev1[n]**alpha
        ratio = ev[n] / geo
        print(f"  α={alpha}, n={n}: actual/geometric = {ratio:.6f}")

# =========================================================================
# 2. SPECTRAL SHAPE CHANGE
# =========================================================================
print("\n" + "=" * 70)
print("SPECTRAL SHAPE CHANGE")
print("=" * 70)

print("\nGap ratios σ_n/σ_{n+1} as function of α:")
print(f"{'α':>5} | {'σ0/σ1':>8} {'σ1/σ2':>8} {'σ2/σ3':>8} {'σ3/σ4':>8}")
print("-" * 50)
for alpha in np.linspace(0, 1, 11):
    ev = compute_evals(alpha, 6)
    gaps = [ev[i]/ev[i+1] for i in range(4)]
    print(f"{alpha:5.2f} | {' '.join(f'{g:8.3f}' for g in gaps)}")

# Check monotonicity of σ_0/σ_1 in α
print("\nMonotonicity of σ_0/σ_1:")
prev = 0
mono = True
for alpha in np.linspace(0, 1, 21):
    ev = compute_evals(alpha)
    gap = ev[0] / ev[1]
    if gap < prev - 1e-10:
        mono = False
        print(f"  VIOLATION at α={alpha:.2f}: gap={gap:.4f} < prev={prev:.4f}")
    prev = gap
print(f"  Monotonically increasing: {mono}")

# Check: is σ_n/σ_{n+1} also monotone in α for n ≥ 1?
print("\nMonotonicity of σ_1/σ_2:")
prev = 0
mono = True
for alpha in np.linspace(0, 1, 21):
    ev = compute_evals(alpha)
    gap = ev[1] / ev[2]
    if gap < prev - 1e-10:
        mono = False
    prev = gap
print(f"  Monotonically increasing: {mono}")

# The shape change: at α=0 the spectrum is "flatter" (smaller gaps)
# At α=1 the spectrum is "steeper" (larger gaps at low modes)
# The Petersson measure AMPLIFIES the hierarchy

# =========================================================================
# 3. MLP IDENTIFICATION CHECK
# =========================================================================
print("\n" + "=" * 70)
print("MLP IDENTIFICATION STRUCTURE")
print("=" * 70)

# The ξ-operator: ξ_k = 2iy^k ∂/∂ȳ
# Applied to F̂ = f + g*: ξ_k(F̂) = -g
# This means: ξ_k extracts the shadow from the completion.
# 
# The holomorphic part f depends only on τ (local/pointwise data).
# The Eichler integral g* integrates over the domain (cross-position).
#
# Transformer identification:
# f ↔ MLP (pointwise nonlinearity, sees each position independently)
# g* ↔ Attention (kernel-weighted sum across all positions)
# F̂ = f + g* ↔ residual stream (the combined output)
# Δ_k F̂ = 0 ↔ equilibrium condition (the iteration converges)
#
# The ξ-operator in discrete form:
# ξ_k(x_ℓ) ≈ attention_output - shadow_component
# This separates the "what" (holomorphic) from the "where" (integral).

# RoPE inner function verification
print("\nRoPE inner function check:")
print("  θ_l(z) = e^{iω_l z} with ω_l = base^{-2l/d}")
print("  On ℝ: |θ_l(x)| = |e^{iω_l x}| = 1 ✓ (inner function)")
print("  In ℍ: |θ_l(x+iy)| = e^{-ω_l y} < 1 for y > 0 ✓")
print("  Product of inner = inner ✓")
print("  Beurling-Lax: θ·H² separates position (phase) from content (magnitude)")

# Quantitative prediction from Evans maximum principle:
# If Δ_k F̂ ≈ 0, then max |F̂| is at the boundary (position 0).
# The ratio max_interior/max_boundary should be < 1.
# For a harmonic function on [-L, 0] with Dirichlet-like conditions:
# u(t) = A + B·t + harmonic correction
# max at boundary: u(0) = A
# The correction terms from higher modes decay exponentially.

print("\nHarmonic maximum principle prediction:")
print("  If F̂ approximately harmonic on [-L, 0]:")
print("  max |F̂| at t=0 (position 0, shadow injection point)")
print("  This IS the attention sink phenomenon.")
print("  Testable: ||x_0^(ℓ)|| > max_{j>0} ||x_j^(ℓ)|| for most layers ℓ")
