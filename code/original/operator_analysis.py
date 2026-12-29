"""
Bounded-Interval Operator Problem: Full Numerical Verification
================================================================
Three operators at k=3/2, L=4.605:
  Op 1: T_K on L^2([ε,Y], y^{k-2}dy)     — theory
  Op 2: T_conv on L^2([a,b], dt)           — implementation
  Op 3: U T_K U^{-1} on L^2([a,b], dt)    — conjugated

Key relation: Op3 kernel = e^{-(t+s)/2} * Op2 kernel
"""
import numpy as np
from scipy import linalg, special, integrate
from scipy.linalg import eigh

# Parameters
k = 1.5
V0 = (k - 1)**2 / 4  # = 0.0625
L = 4.605  # log(Y/ε)
a, b = -L, 0.0
N = 400  # discretization points

# =========================================================================
# 1. DISCRETIZE ALL THREE OPERATORS
# =========================================================================

# Discretization grid in t-coordinates
dt = (b - a) / N
t = np.linspace(a + dt/2, b - dt/2, N)  # midpoints

# --- Operator 2: convolution kernel on L^2([a,b], dt) ---
def kernel_conv(t, s, k):
    """(2 cosh((t-s)/2))^{-k}"""
    return (2 * np.cosh((t - s) / 2))**(-k)

K2 = np.zeros((N, N))
for i in range(N):
    for j in range(N):
        K2[i, j] = kernel_conv(t[i], t[j], k) * dt
        
# --- Operator 3: conjugated kernel on L^2([a,b], dt) ---
K3 = np.zeros((N, N))
for i in range(N):
    for j in range(N):
        K3[i, j] = np.exp(-(t[i] + t[j])/2) * kernel_conv(t[i], t[j], k) * dt

# --- Operator 1: T_K on L^2([ε,Y], y^{k-2}dy) ---
# In y-coordinates: kernel (y+y')^{-k}, measure y^{k-2}dy
y = np.exp(t)  # y_i = e^{t_i}
dy = y * dt     # dy = y dt (change of variables)

K1 = np.zeros((N, N))
for i in range(N):
    for j in range(N):
        K1[i, j] = (y[i] + y[j])**(-k) * y[j]**(k-2) * dy[j]

# =========================================================================
# 2. COMPUTE EIGENVALUES
# =========================================================================

print("=" * 70)
print("EIGENVALUE VERIFICATION")
print("=" * 70)

# Operator 2
evals2, evecs2 = eigh(K2)
evals2 = evals2[::-1]  # descending
evecs2 = evecs2[:, ::-1]
print(f"\nOperator 2 (T_conv, L^2(dt)) eigenvalues:")
print(f"  Computed: {evals2[:6]}")
print(f"  Expected: [1.1109, 0.3873, 0.1011, 0.0236, 0.0052]")

# Operator 3
evals3, evecs3 = eigh(K3)
evals3 = evals3[::-1]
evecs3 = evecs3[:, ::-1]
print(f"\nOperator 3 (UT_K U^{-1}, L^2(dt)) eigenvalues:")
print(f"  Computed: {evals3[:6]}")
print(f"  Expected: [29.55, 4.27, 0.95, 0.22, 0.051]")

# Operator 1 (with Petersson measure)
# Need to be careful: K1 is already integrated against the measure
evals1, evecs1 = eigh(K1)
evals1 = evals1[::-1]
evecs1 = evecs1[:, ::-1]
print(f"\nOperator 1 (T_K, L^2(dμ_k)) eigenvalues:")
print(f"  Computed: {evals1[:6]}")
print(f"  Expected: [29.55, 4.27, 0.95, 0.22, 0.051]")

# =========================================================================
# 3. EIGENVALUE RATIOS
# =========================================================================

print(f"\n{'='*70}")
print("EIGENVALUE RATIOS (Op3/Op2 = T_K/T_conv)")
print(f"{'='*70}")
ratios = evals3[:6] / evals2[:6]
print(f"  Ratios: {ratios}")

# D(t) = e^{-t/2}
D = np.exp(-t/2)
D_min = np.exp(-b/2)  # = 1
D_max = np.exp(-a/2)  # = e^{L/2}
print(f"\n  D(t) = e^{{-t/2}}: D_min={D_min:.3f}, D_max={D_max:.3f}")
print(f"  D_max^2 = {D_max**2:.3f}")
print(f"  Min-max bounds: [{D_min**2:.3f}, {D_max**2:.3f}] × σ_n^conv")

# =========================================================================
# 4. PLANCHEREL VALUES AND CORRECTION FACTORS
# =========================================================================

print(f"\n{'='*70}")
print("PLANCHEREL SYMBOL AND CORRECTION FACTORS")
print(f"{'='*70}")

def plancherel(xi, k):
    """Plancherel density: |Γ(k/2 + iξ)|^2 / Γ(k)"""
    return np.abs(special.gamma(k/2 + 1j*xi))**2 / special.gamma(k)

xi_n = np.array([n * np.pi / L for n in range(6)])
planch_values = np.array([plancherel(xi, k) for xi in xi_n])

print(f"\n  ξ_n = nπ/L: {xi_n[:6]}")
print(f"  Plancherel σ̂(ξ_n): {planch_values[:6]}")
print(f"  Expected:           [3.545, 0.658, 0.113, 0.016, 0.002]")

C_n = evals2[:6] / planch_values[:6]
print(f"\n  Correction factors C_n = σ_n^conv / σ̂(ξ_n): {C_n}")
print(f"  Expected: [0.313, 0.588, 0.896, 1.445, 2.353]")

# =========================================================================
# 5. EIGENBASIS OVERLAPS
# =========================================================================

print(f"\n{'='*70}")
print("EIGENBASIS OVERLAPS")
print(f"{'='*70}")

# Neumann cosines
def neumann_cosine(n, t_arr, a, L):
    if n == 0:
        return np.ones_like(t_arr) / np.sqrt(L)
    return np.sqrt(2/L) * np.cos(n * np.pi * (t_arr - a) / L)

# Robin eigenfunctions 
def robin_efunc(n, t_arr, a, L, k):
    if n == 0:
        v = np.exp((k-1)*(t_arr - a)/2)
        return v / np.sqrt(np.sum(v**2) * dt)
    v = np.cos(n*np.pi*(t_arr-a)/L) + ((k-1)*L/(2*n*np.pi)) * np.sin(n*np.pi*(t_arr-a)/L)
    return v / np.sqrt(np.sum(v**2) * dt)

# Overlaps: Op2 eigenfunctions vs cosines
print("\nOp2 eigenfunctions vs Neumann cosines:")
for n in range(6):
    cos_n = neumann_cosine(n, t, a, L)
    overlap = np.abs(np.sum(evecs2[:, n] * cos_n * dt) / 
                     (np.sqrt(np.sum(evecs2[:, n]**2 * dt)) * np.sqrt(np.sum(cos_n**2 * dt))))
    print(f"  n={n}: overlap = {overlap:.4f}")

# Overlaps: Op2 eigenfunctions vs Robin
print("\nOp2 eigenfunctions vs Robin eigenfunctions:")
for n in range(6):
    rob_n = robin_efunc(n, t, a, L, k)
    overlap = np.abs(np.sum(evecs2[:, n] * rob_n * dt) /
                     (np.sqrt(np.sum(evecs2[:, n]**2 * dt)) * np.sqrt(np.sum(rob_n**2 * dt))))
    print(f"  n={n}: overlap = {overlap:.4f}")

# =========================================================================
# 6. PATH A: COMMUTATOR ANALYSIS
# =========================================================================

print(f"\n{'='*70}")
print("PATH A: COMMUTATIVITY ANALYSIS")
print(f"{'='*70}")

# Build L_k matrix (Schrödinger operator with Robin BCs)
# -d²/dt² + V0, discretized with finite differences + Robin BCs
Lk_mat = np.zeros((N, N))
for i in range(N):
    Lk_mat[i, i] = 2.0/dt**2 + V0
    if i > 0:
        Lk_mat[i, i-1] = -1.0/dt**2
    if i < N-1:
        Lk_mat[i, i+1] = -1.0/dt**2

# Robin BCs: v'(a) = (k-1)/2 * v(a), v'(b) = (k-1)/2 * v(b)
alpha_robin = (k-1)/2
# Modify boundary entries for Robin conditions
Lk_mat[0, 0] += alpha_robin / dt  # left boundary
Lk_mat[-1, -1] -= alpha_robin / dt  # right boundary (sign depends on convention)

# Commutator [T_conv, L_k]
commutator = K2 @ Lk_mat - Lk_mat @ K2
comm_norm = np.linalg.norm(commutator, 'fro')
op_norm = np.linalg.norm(K2, 'fro') * np.linalg.norm(Lk_mat, 'fro')
print(f"\n  ||[T_conv, L_k]||_F / (||T_conv||_F × ||L_k||_F) = {comm_norm/op_norm:.6f}")

# Check: does T_conv commute with -d²/dt² (Neumann)?
Lk_neumann = np.zeros((N, N))
for i in range(N):
    Lk_neumann[i, i] = 2.0/dt**2
    if i > 0:
        Lk_neumann[i, i-1] = -1.0/dt**2
    if i < N-1:
        Lk_neumann[i, i+1] = -1.0/dt**2
# Neumann: v'(a)=0, v'(b)=0 (natural for finite differences)

comm_neumann = K2 @ Lk_neumann - Lk_neumann @ K2
comm_neumann_norm = np.linalg.norm(comm_neumann, 'fro')
neumann_norm = np.linalg.norm(K2, 'fro') * np.linalg.norm(Lk_neumann, 'fro')
print(f"  ||[T_conv, -d²/dt²]||_F / norms = {comm_neumann_norm/neumann_norm:.6f}")

# If T_conv = h_L(L_k), then they must share eigenbasis
# Check: can we express eigenvalues of T_conv as a function of eigenvalues of L_k?
lk_evals, lk_evecs = eigh(Lk_mat * dt)  # scale by dt for proper discretization
lk_evals_sorted = np.sort(lk_evals)

print(f"\n  L_k eigenvalues (first 6): {lk_evals_sorted[:6]}")
print(f"  Expected: [0, 0.528, 1.924, 4.251, 7.509, ...]")

# =========================================================================
# 7. PATH B: D²-WEIGHTED RAYLEIGH QUOTIENTS  
# =========================================================================

print(f"\n{'='*70}")
print("PATH B: D²-WEIGHTED RAYLEIGH QUOTIENTS")
print(f"{'='*70}")

D_vec = np.exp(-t/2)  # D(t) = e^{-t/2}

print("\nEigenvalue ratio analysis (σ_n^{Op3} / σ_n^{Op2}):")
print("  If φ_n are Op2 eigenfunctions, ratio ≈ <D²φ_n, φ_n>/<φ_n, φ_n>")

for n in range(6):
    phi_n = evecs2[:, n]
    D2_expectation = np.sum(D_vec**2 * phi_n**2 * dt) / np.sum(phi_n**2 * dt)
    actual_ratio = evals3[n] / evals2[n] if evals2[n] > 1e-10 else float('nan')
    print(f"  n={n}: <D²φ_n,φ_n>/<φ_n,φ_n> = {D2_expectation:.3f}, "
          f"actual ratio = {actual_ratio:.3f}, "
          f"discrepancy = {abs(D2_expectation - actual_ratio)/actual_ratio*100:.1f}%")

# =========================================================================
# 8. PATH C: ZWEGERS COMPLETION ANALYSIS
# =========================================================================

print(f"\n{'='*70}")
print("PATH C: ZWEGERS COMPLETION / UNITARY EQUIVALENCE ANALYSIS")
print(f"{'='*70}")

# Check: is there a unitary V such that V T_conv V^* = T_3?
# If so, T_conv and T_3 would have same eigenvalues — they don't.
print(f"\n  Op2 eigenvalues: {evals2[:5]}")
print(f"  Op3 eigenvalues: {evals3[:5]}")
print(f"  Different eigenvalues → NO unitary equivalence in L²(dt)")

# But: T_3 = D T_conv D as operators
# Verify this numerically
K3_from_DK2D = np.zeros((N, N))
for i in range(N):
    for j in range(N):
        K3_from_DK2D[i, j] = D_vec[i] * K2[i, j] * D_vec[j]

error_DK2D = np.linalg.norm(K3 - K3_from_DK2D, 'fro') / np.linalg.norm(K3, 'fro')
print(f"\n  Verify T_3 = D·T_conv·D: relative error = {error_DK2D:.2e}")

# The weighted inner product space L²([a,b], D⁻²dt) = L²([a,b], e^t dt)
# In this space, D is the unitary! Because:
# <Df, Dg>_{D^{-2}dt} = ∫ D(t)f(t) D(t)g(t) D(t)^{-2} dt = ∫ f(t)g(t) dt = <f,g>_{dt}
print(f"\n  Key observation: define the weighted space L²([a,b], e^t dt)")
print(f"  Then T_conv on L²(dt) is congruent to T_3 on L²(dt)")
print(f"  And T_3 is unitarily equiv to T_K on L²(dμ_k)")

# What is L²([a,b], e^t dt)?  In y-coordinates (y=e^t): e^t dt = dy
# So L²([a,b], e^t dt) = L²([ε,Y], dy) — Lebesgue measure in y-space!
print(f"\n  L²([a,b], e^t dt) ≅ L²([ε,Y], dy) — Lebesgue in y-space!")
print(f"  This is NEITHER Petersson measure NOR Lebesgue in t-space")

# =========================================================================
# 9. THE RESOLUTION: BRIDGE OPERATOR
# =========================================================================

print(f"\n{'='*70}")
print("THE RESOLUTION: THE THREE-SPACE BRIDGE")
print(f"{'='*70}")

# The three L² spaces and their operators:
# Space A: L²([ε,Y], y^{k-2}dy) — Petersson      → Op 1 (T_K)
# Space B: L²([a,b], dt)         — Lebesgue in t  → Op 2 (T_conv) 
# Space C: L²([a,b], dt)         — same space      → Op 3 (UT_K U^{-1})

# U: A → C is unitary
# The map from Op2 to Op3: T_3 = D·T_conv·D where D = e^{-t/2}

# Define the BRIDGE operator: T_conv in L²([a,b], e^t dt)
# Its matrix representation:
# <T_conv f, g>_{e^t dt} = ∫∫ K_conv(t,s) f(s) g(t) e^t ds dt

# Eigenvalue problem in L²(e^t dt): find (σ, f) such that T_conv f = σf
# where orthogonality is in L²(e^t dt): ∫ f_n f_m e^t dt = δ_{nm}

# This is a generalized eigenvalue problem: K2_weighted v = σ M v
# where M_ij = e^{t_i} δ_ij dt (the mass matrix)
M_weight = np.diag(np.exp(t) * dt)
# Actually for the GEP: (K2/dt) v = σ (M/dt) v, or K2_mat v = σ M_mat v

K2_mat = np.zeros((N, N))
for i in range(N):
    for j in range(N):
        K2_mat[i, j] = kernel_conv(t[i], t[j], k) * dt  # already has dt

# GEP: K2_mat v = σ * diag(e^t * dt) * v
# But K2_mat already has dt in it. Let's do it properly.
# T_conv in L²(e^t dt): ∫ K(t,s) f(s) ds = σ f(t)
# Same PDE, just different inner product for orthogonality.
# The eigenvalues of T_conv don't change — only eigenfunctions' 
# normalization does. Wait, that's not right.

# Actually, T_conv as an operator on L²(e^t dt):
# (T_conv f)(t) = ∫_a^b K(t,s) f(s) ds
# This is the SAME integral operator, just on a different Hilbert space.
# The eigenvalues DO change because the adjoint changes.
# In L²(e^t dt), the adjoint of T_conv is:
# (T_conv* g)(s) = ∫_a^b K(t,s) g(t) e^t/e^s dt ... no, let me think.

# Actually, T_conv with kernel K(t,s) = (2cosh((t-s)/2))^{-k} 
# is symmetric: K(t,s) = K(s,t). So in L²(dt), it's self-adjoint.
# In L²(e^t dt), it's NOT self-adjoint because:
# <T_conv f, g>_{e^t} = ∫ (∫ K(t,s) f(s) ds) g(t) e^t dt
# <f, T_conv g>_{e^t} = ∫ f(s) (∫ K(t,s) g(t) dt) e^s ds
# For self-adjointness we'd need K(t,s)e^t = K(s,t)e^s, i.e., e^t = e^s. No.

# So in L²(e^t dt), the relevant self-adjoint operator is:
# (T̃f)(t) = e^{-t/2} ∫ K(t,s) e^{s/2} f(s) ds  ... hmm let me think differently.

# Actually, the correct approach: T_3 = D T_conv D, and T_3 IS self-adjoint 
# in L²(dt). But its relationship to the weighted space is:
# 
# Define W: L²(dt) → L²(e^t dt) by (Wf)(t) = e^{-t/2} f(t). This is unitary:
# <Wf, Wg>_{e^t dt} = ∫ e^{-t/2}f(t) e^{-t/2}g(t) e^t dt = ∫ f(t)g(t) dt = <f,g>_{dt}
#
# Then: W T_3 W^{-1} = e^{-t/2} · D T_conv D · e^{t/2} 
#                     = e^{-t/2} · e^{-t/2} T_conv e^{-t/2} · e^{t/2}
#                     = e^{-t} T_conv  ... this isn't right.

# Let me be very careful. D(t) = e^{-t/2}.
# W: L²(dt) → L²(e^t dt), (Wf)(t) = e^{-t/2}f(t), unitary.
# W^{-1}: L²(e^t dt) → L²(dt), (W^{-1}g)(t) = e^{t/2}g(t).
# 
# W T_3 W^{-1} g(t) = e^{-t/2} (T_3 (e^{t/2}g))(t)
#   = e^{-t/2} ∫ e^{-(t+s)/2} K_conv(t,s) e^{s/2}g(s) ds
#   = e^{-t/2} e^{-t/2} ∫ K_conv(t,s) g(s) ds
#   = e^{-t} (T_conv g)(t)
#
# So W T_3 W^{-1} = M_{e^{-t}} · T_conv, which is NOT self-adjoint.
# This approach doesn't clean things up.

# The cleanest statement is:
# T_3 = D T_conv D with D = e^{-t/2}
# T_3 is unitarily equivalent to T_K (the theory's operator)
# T_conv is the implementation's operator
# They have the SAME eigenvalue ordering but DIFFERENT eigenvalue magnitudes

# The ratio σ_n^{T_K}/σ_n^{T_conv} depends on how the n-th eigenfunction
# of T_conv distributes weight across the interval relative to D².

print("\nFull eigenvalue bridge:")
print(f"{'n':>3} {'σ_conv':>10} {'σ_TK':>10} {'ratio':>10} {'<D²φ,φ>':>10} {'Planch':>10} {'C_n':>10}")
for n in range(6):
    phi = evecs2[:, n]
    D2_exp = np.sum(D_vec**2 * phi**2 * dt) / np.sum(phi**2 * dt)
    planch = plancherel(n*np.pi/L, k)
    cn = evals2[n]/planch if planch > 1e-15 else float('nan')
    ratio = evals3[n]/evals2[n] if evals2[n] > 1e-10 else float('nan')
    print(f"{n:3d} {evals2[n]:10.4f} {evals3[n]:10.4f} {ratio:10.3f} {D2_exp:10.3f} {planch:10.4f} {cn:10.3f}")

# =========================================================================
# 10. BBGM ASYMPTOTIC ANALYSIS
# =========================================================================

print(f"\n{'='*70}")
print("BBGM ASYMPTOTIC ANALYSIS")
print(f"{'='*70}")

# BBGM first-order: σ_n ≈ σ̂(ξ_n) where ξ_n = nπ/L (for n ≥ 1)
# For n=0: σ_0 ≈ σ̂(0) * (1 + boundary correction)
# The correction factors C_n should approach 1 as L → ∞

print("\nCorrection factors at various L values:")
for L_test in [2.0, 4.605, 8.0, 15.0, 30.0]:
    a_test = -L_test
    N_test = max(200, int(50 * L_test))
    dt_test = L_test / N_test
    t_test = np.linspace(a_test + dt_test/2, -dt_test/2, N_test)
    
    K_test = np.zeros((N_test, N_test))
    for i in range(N_test):
        for j in range(N_test):
            K_test[i, j] = (2*np.cosh((t_test[i]-t_test[j])/2))**(-k) * dt_test
    
    evals_test = np.sort(np.linalg.eigvalsh(K_test))[::-1]
    
    C_test = []
    for n in range(min(5, N_test)):
        xi = n * np.pi / L_test
        p = plancherel(xi, k)
        C_test.append(evals_test[n] / p if p > 1e-15 else float('nan'))
    
    print(f"  L={L_test:5.1f}: C_n = [{', '.join(f'{c:.3f}' for c in C_test)}]")

# =========================================================================
# 11. GAILLAC-GAUTIER COMMUTING OPERATOR (k=1 check)
# =========================================================================

print(f"\n{'='*70}")
print("GAILLAC-GAUTIER CHECK: k=1 vs k=3/2 COMMUTATION")
print(f"{'='*70}")

for k_test in [1.0, 1.5]:
    N_gg = 200
    dt_gg = L / N_gg
    t_gg = np.linspace(a + dt_gg/2, b - dt_gg/2, N_gg)
    
    # T_conv
    K_gg = np.zeros((N_gg, N_gg))
    for i in range(N_gg):
        for j in range(N_gg):
            K_gg[i, j] = (2*np.cosh((t_gg[i]-t_gg[j])/2))**(-k_test) * dt_gg
    
    # -d²/dt² (Neumann)
    Lk_gg = np.zeros((N_gg, N_gg))
    for i in range(N_gg):
        Lk_gg[i, i] = 2.0/dt_gg**2
        if i > 0: Lk_gg[i, i-1] = -1.0/dt_gg**2
        if i < N_gg-1: Lk_gg[i, i+1] = -1.0/dt_gg**2
    
    comm = K_gg @ Lk_gg - Lk_gg @ K_gg
    rel_comm = np.linalg.norm(comm, 'fro') / (np.linalg.norm(K_gg, 'fro') * np.linalg.norm(Lk_gg, 'fro'))
    print(f"  k={k_test}: ||[T_conv, -d²/dt²]||/norms = {rel_comm:.6f}")

print(f"\n{'='*70}")
print("ANALYSIS COMPLETE")
print(f"{'='*70}")
