#!/usr/bin/env python3
"""
THE EXPERIMENT: Does a real transformer converge toward Δ_k ≈ 0?

Hardware: RTX 4090 (24GB), or any GPU that fits a 7-8B model.
Time: ~2 minutes per sequence.

What it measures:
  1. ||L_k x^ℓ|| / ||x^ℓ|| at each layer (harmonicity by depth)
  2. Spectral decomposition of Attn vs MLP outputs (low-pass test)
  3. Attention profile vs Plancherel density (kernel identity test)
  4. Activation norms by position (maximum principle test)

If the framework is right:
  - Harmonicity increases with depth (ratio decreases)
  - Attention output is spectrally low-pass (>80% in modes 0-1)
  - Attention profile correlates with Plancherel density (r > 0.9)
  - Max activation is at position 0 (shadow/system prompt position)

Usage:
  pip install torch transformers accelerate scipy numpy
  python run_harmonicity_test.py [--model meta-llama/Meta-Llama-3-8B]
"""

import argparse
import numpy as np
import torch
from scipy.special import gamma as G

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--model', default='meta-llama/Meta-Llama-3-8B',
                   help='HuggingFace model name')
    p.add_argument('--dtype', default='float16',
                   choices=['float16', 'bfloat16', 'float32'])
    p.add_argument('--prompt', default=None,
                   help='Custom prompt (default: a long multi-topic passage)')
    p.add_argument('--max-tokens', type=int, default=512)
    p.add_argument('--k-range', nargs=2, type=float, default=[1.2, 2.0],
                   help='Range of k values to scan')
    p.add_argument('--k-steps', type=int, default=9)
    return p.parse_args()

# =========================================================================
# Core measurement functions
# =========================================================================

def recency_laplacian(f_pos, y, k):
    """
    Compute L_k f where f is the residual stream as a function of position.
    
    L_k f(y) = -y^{2-k} d/dy (y^k f'(y))
    
    f_pos: (seq_len, d_model) — residual stream at each position
    y: (seq_len,) — recency parameters
    k: float — weight parameter
    
    Returns: (seq_len, d_model) — L_k applied to each embedding dimension
    """
    dy = np.diff(y)
    
    # f'(y) via central differences
    fp = np.zeros_like(f_pos)
    fp[1:-1] = (f_pos[2:] - f_pos[:-2]) / (y[2:] - y[:-2])[:, None]
    fp[0] = (f_pos[1] - f_pos[0]) / (y[1] - y[0])
    fp[-1] = (f_pos[-1] - f_pos[-2]) / (y[-1] - y[-2])
    
    # y^k f'
    ykfp = (y**k)[:, None] * fp
    
    # d/dy (y^k f')
    d_ykfp = np.zeros_like(f_pos)
    d_ykfp[1:-1] = (ykfp[2:] - ykfp[:-2]) / (y[2:] - y[:-2])[:, None]
    d_ykfp[0] = (ykfp[1] - ykfp[0]) / (y[1] - y[0])
    d_ykfp[-1] = (ykfp[-1] - ykfp[-2]) / (y[-1] - y[-2])
    
    # L_k f = -y^{2-k} d/dy(y^k f')
    Lf = -(y**(2-k))[:, None] * d_ykfp
    return Lf

def petersson_norm(f_pos, y, k):
    """||f||² in L²(dμ_k) where dμ_k = y^{k-2} dy."""
    w = y**(k-2)
    dy = np.gradient(y)
    return np.sqrt(np.sum(f_pos**2 * w[:, None] * dy[:, None]))

def spectral_decompose(f_pos, y, k, n_modes=8):
    """
    Project f onto Neumann cosines in log-coordinates.
    Returns coefficients c_n and energy fractions.
    """
    t = np.log(y)
    L = t[-1] - t[0]
    a = t[0]
    w = y**(k-2)
    dy = np.gradient(y)
    
    coeffs = []
    for n in range(n_modes):
        phi_n = np.cos(n * np.pi * (t - a) / L)
        # Project each embedding dimension
        num = np.sum(f_pos * phi_n[:, None] * w[:, None] * dy[:, None], axis=0)
        den = np.sum(phi_n**2 * w * dy)
        cn = num / (den + 1e-15)
        coeffs.append(cn)
    
    # Energy in each mode (summed over embedding dimensions)
    energies = np.array([np.sum(c**2) for c in coeffs])
    total = np.sum(energies)
    fractions = energies / (total + 1e-15)
    
    return coeffs, energies, fractions

def plancherel_density(xi, k):
    """The K-type-k Plancherel density: |Γ(k/2 + iξ)|² / Γ(k)."""
    return np.abs(G(k/2 + 1j*xi))**2 / G(k)

# =========================================================================
# Main experiment
# =========================================================================

def main():
    args = parse_args()
    
    print("=" * 70)
    print("HARMONICITY TEST: Is the transformer a harmonic Maass form solver?")
    print("=" * 70)
    print(f"\nModel: {args.model}")
    
    # Default prompt: multi-topic passage that exercises many modes
    if args.prompt is None:
        args.prompt = (
            "The mathematical framework connecting mock modular forms to "
            "language model memory reveals a deep structural identity. "
            "Self-attention computes a kernel-weighted integral over positions, "
            "which is precisely the Eichler integral from 1957 number theory. "
            "The MLP layers provide pointwise transformations — the holomorphic "
            "part of the mock modular form. Together, they solve a boundary "
            "value problem on the hyperbolic plane, with the system prompt "
            "providing boundary conditions at the cusp. The spectral hierarchy "
            "that emerges — identity first, then behavior, then episodes — "
            "is determined by the Plancherel density of SL(2,R), not by the "
            "training data or architecture. Every transformer implements this "
            "structure. The question is whether it converges to the harmonic "
            "equilibrium that the mathematics predicts."
        )
    
    # =====================================================================
    # Load model
    # =====================================================================
    print("\nLoading model...")
    from transformers import AutoTokenizer, AutoModelForCausalLM
    
    dtype_map = {
        'float16': torch.float16,
        'bfloat16': torch.bfloat16,
        'float32': torch.float32
    }
    
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        torch_dtype=dtype_map[args.dtype],
        device_map="auto",
        output_hidden_states=True,
    )
    model.eval()
    
    # =====================================================================
    # Run forward pass
    # =====================================================================
    print("Running forward pass...")
    inputs = tokenizer(args.prompt, return_tensors="pt",
                       max_length=args.max_tokens, truncation=True)
    inputs = {k: v.to(model.device) for k, v in inputs.items()}
    
    with torch.no_grad():
        outputs = model(**inputs, output_hidden_states=True)
    
    # Extract hidden states: tuple of (n_layers+1) tensors, each (1, seq_len, d)
    hidden_states = [h.squeeze(0).float().cpu().numpy() 
                     for h in outputs.hidden_states]
    n_layers = len(hidden_states) - 1
    seq_len = hidden_states[0].shape[0]
    d_model = hidden_states[0].shape[1]
    
    print(f"  Layers: {n_layers}, Sequence length: {seq_len}, "
          f"Embedding dim: {d_model}")
    
    # =====================================================================
    # Setup recency parameters
    # =====================================================================
    # y_j = exp(-α(T - t_j)) where t_j = j/seq_len
    # With α chosen so y ranges from eps to 1
    alpha = 5.0  # controls recency decay
    positions = np.arange(seq_len) / seq_len
    y = np.exp(-alpha * (1.0 - positions))  # y[0] ≈ e^{-5} ≈ 0.007, y[-1] = 1
    y = np.clip(y, 1e-4, 1.0)
    
    L = np.log(y[-1] / y[0])
    print(f"  Recency span: y ∈ [{y[0]:.4f}, {y[-1]:.4f}], L = {L:.2f}")
    
    # =====================================================================
    # TEST 1: Harmonicity by layer
    # =====================================================================
    print("\n" + "=" * 70)
    print("TEST 1: Harmonicity ||L_k x^ℓ|| / ||x^ℓ|| by layer")
    print("=" * 70)
    
    k_values = np.linspace(args.k_range[0], args.k_range[1], args.k_steps)
    
    # Find the k that gives best harmonicity at the deepest layer
    best_k = None
    best_final_ratio = float('inf')
    
    for k in k_values:
        ratios = []
        for ell in range(n_layers + 1):
            x = hidden_states[ell]
            Lx = recency_laplacian(x, y, k)
            x_norm = petersson_norm(x, y, k)
            Lx_norm = petersson_norm(Lx, y, k)
            ratios.append(Lx_norm / (x_norm + 1e-15))
        
        if ratios[-1] < best_final_ratio:
            best_final_ratio = ratios[-1]
            best_k = k
            best_ratios = ratios
    
    print(f"\nBest k = {best_k:.2f} (final harmonicity ratio: {best_final_ratio:.4f})")
    print(f"\n{'Layer':>6} {'||L_k x||/||x||':>16} {'trend':>8}")
    print("-" * 35)
    for ell in range(0, n_layers + 1, max(1, n_layers // 15)):
        trend = ""
        if ell > 0:
            trend = "↓" if best_ratios[ell] < best_ratios[ell-1] else "↑"
        print(f"{ell:6d} {best_ratios[ell]:16.4f} {trend:>8}")
    
    # Did harmonicity increase?
    ratio_init = best_ratios[0]
    ratio_final = best_ratios[-1]
    ratio_min = min(best_ratios)
    min_layer = best_ratios.index(ratio_min)
    
    print(f"\n  Initial: {ratio_init:.4f}")
    print(f"  Final:   {ratio_final:.4f}")
    print(f"  Minimum: {ratio_min:.4f} (layer {min_layer})")
    print(f"  Reduction: {(1 - ratio_final/ratio_init)*100:.1f}%")
    
    if ratio_final < ratio_init * 0.7:
        print("\n  ✓ HARMONICITY INCREASES WITH DEPTH (>30% reduction)")
    elif ratio_final < ratio_init * 0.9:
        print("\n  ~ Mild harmonicity increase (10-30% reduction)")
    else:
        print("\n  ✗ No clear harmonicity increase")
    
    # =====================================================================
    # TEST 2: Spectral content of layer differences (Attn vs MLP proxy)
    # =====================================================================
    print("\n" + "=" * 70)
    print("TEST 2: Spectral content by layer (attention is low-pass?)")
    print("=" * 70)
    
    k = best_k
    # Layer differences approximate Attn + MLP contributions
    # In a real model we'd hook into the attention and MLP separately
    # Here we use the residual stream difference as a proxy
    
    low_mode_fracs = []
    for ell in range(1, n_layers + 1):
        delta = hidden_states[ell] - hidden_states[ell-1]  # ≈ Attn + MLP
        _, _, fracs = spectral_decompose(delta, y, k, n_modes=8)
        low_frac = fracs[0] + fracs[1]  # modes 0-1
        low_mode_fracs.append(low_frac)
    
    print(f"\nFraction of update energy in modes 0-1 (at k={k:.2f}):")
    print(f"{'Layer':>6} {'modes 0-1':>12} {'modes 2+':>12} {'low-pass?':>10}")
    print("-" * 45)
    for ell in range(0, n_layers, max(1, n_layers // 10)):
        lf = low_mode_fracs[ell]
        print(f"{ell+1:6d} {lf*100:11.1f}% {(1-lf)*100:11.1f}% "
              f"{'✓' if lf > 0.6 else '':>10}")
    
    avg_low = np.mean(low_mode_fracs)
    print(f"\n  Average: {avg_low*100:.1f}% in modes 0-1")
    
    # =====================================================================
    # TEST 3: Maximum principle (activation norms by position)
    # =====================================================================
    print("\n" + "=" * 70)
    print("TEST 3: Maximum principle (max activation at position 0?)")
    print("=" * 70)
    
    # At the final layer, compute ||x(j)||² for each position j
    final_state = hidden_states[-1]
    pos_norms = np.linalg.norm(final_state, axis=1)
    max_pos = np.argmax(pos_norms)
    
    print(f"\n  Position of max activation norm: {max_pos}")
    print(f"  Max norm: {pos_norms[max_pos]:.2f}")
    print(f"  Position 0 norm: {pos_norms[0]:.2f}")
    print(f"  Mean norm: {np.mean(pos_norms):.2f}")
    print(f"  Ratio max/mean: {pos_norms[max_pos]/np.mean(pos_norms):.2f}")
    
    if max_pos <= 2:  # position 0 or very close
        print("\n  ✓ MAXIMUM AT BOUNDARY (consistent with harmonic max principle)")
    else:
        print(f"\n  ✗ Maximum at position {max_pos}, not at boundary")
        print(f"    (But check: position 0 is rank {np.sum(pos_norms >= pos_norms[0])} "
              f"of {seq_len})")
    
    # =====================================================================
    # TEST 4: Plancherel profile match
    # =====================================================================
    print("\n" + "=" * 70)
    print("TEST 4: Does the spectral profile match Plancherel density?")
    print("=" * 70)
    
    # Use the middle layer's residual stream
    mid_layer = n_layers // 2
    _, energies, fracs = spectral_decompose(hidden_states[mid_layer], y, k, n_modes=8)
    
    # Plancherel prediction
    xi_vals = np.array([n * np.pi / L for n in range(8)])
    plancherel = np.array([plancherel_density(xi, k) for xi in xi_vals])
    plancherel_norm = plancherel / plancherel[0]
    measured_norm = fracs / (fracs[0] + 1e-15)
    
    print(f"\n{'Mode':>6} {'Measured':>12} {'Plancherel':>12} {'Ratio':>10}")
    print("-" * 45)
    for n in range(8):
        r = measured_norm[n] / (plancherel_norm[n] + 1e-15)
        print(f"{n:6d} {measured_norm[n]:12.4f} {plancherel_norm[n]:12.4f} {r:10.2f}")
    
    # Log-correlation
    valid = measured_norm > 1e-8
    if np.sum(valid) > 2:
        corr = np.corrcoef(
            np.log(measured_norm[valid] + 1e-15),
            np.log(plancherel_norm[valid] + 1e-15)
        )[0, 1]
        print(f"\n  Log-correlation: {corr:.4f}")
    
    # =====================================================================
    # Summary
    # =====================================================================
    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)
    print(f"""
  Model: {args.model}
  Best k: {best_k:.2f}
  Harmonicity reduction: {(1-ratio_final/ratio_init)*100:.1f}%
  Low-mode fraction (avg): {avg_low*100:.1f}%
  Max activation at position: {max_pos}
  
  Save these results. They are the first empirical test of whether
  a real transformer converges toward the harmonic equilibrium
  Δ_k F̂ = 0 predicted by the mock modular form framework.
""")

if __name__ == '__main__':
    main()
