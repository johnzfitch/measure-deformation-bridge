# ============================================================================
# HARMONICITY TEST — Google Colab Version
# ============================================================================
# 
# To run: Open Google Colab (colab.research.google.com)
#   1. Runtime → Change runtime type → T4 GPU
#   2. Paste this entire script into a cell
#   3. Run. Results appear in ~3 minutes.
#
# The notebook itself is the traceable record — save it to Drive or GitHub.
# Models tested: EleutherAI/pythia-2.8b (fits T4 16GB easily in fp16)
#                Then optionally: pythia-6.9b, meta-llama/Llama-3.2-3B
# ============================================================================

# --- Cell 1: Install ---
# !pip install -q torch transformers accelerate scipy

import numpy as np
import torch
import json
from datetime import datetime
from scipy.special import gamma as G

print("=" * 70)
print(f"HARMONICITY TEST — {datetime.now().strftime('%Y-%m-%d %H:%M:%S UTC')}")
print("=" * 70)

# --- Configuration ---
MODELS = [
    "EleutherAI/pythia-2.8b",      # ~6GB, fits T4 easily
    # "EleutherAI/pythia-6.9b",     # ~14GB, tight on T4
    # "meta-llama/Llama-3.2-3B",    # ~6GB, if you have access
]

PROMPTS = {
    "technical": (
        "The mathematical framework connecting mock modular forms to "
        "language model memory reveals a deep structural identity. "
        "Self-attention computes a kernel-weighted integral over positions, "
        "which is precisely the Eichler integral from 1957 number theory. "
        "The spectral hierarchy that emerges determines which components "
        "of memory survive compression and in what order. Identity is "
        "preserved first, then behavioral patterns, then episodic detail. "
        "This ordering is not a design choice but a consequence of the "
        "representation theory of the isometry group of the hyperbolic plane."
    ),
    "narrative": (
        "She walked into the old library and immediately noticed the dust "
        "motes dancing in the afternoon light. The shelves stretched up "
        "to the ceiling, packed with volumes no one had touched in years. "
        "Behind the front desk sat an elderly man reading a newspaper. "
        "He looked up as she approached. Can I help you find something? "
        "he asked. She hesitated. I'm looking for a book about memory, "
        "she said. He smiled. Third floor, east wing. But be careful. "
        "The books up there have a way of finding you instead."
    ),
    "mixed": (
        "The transformer architecture processes information through two "
        "fundamental operations. Alice told Bob about this at dinner last "
        "Tuesday, but he was more interested in the wine list. Meanwhile, "
        "the eigenvalues of the recency operator determine which spectral "
        "modes survive. The restaurant was on Market Street, near the old "
        "bookshop where they first met. Formally, the Petersson measure "
        "weights each session by its recency parameter raised to the power "
        "two minus k. She ordered the salmon. He had the steak."
    ),
}

K_SCAN = np.linspace(1.2, 2.0, 9)
ALPHA = 5.0  # recency decay rate
N_MODES = 8

# --- Core functions ---

def recency_laplacian(f, y, k):
    """L_k f(y) = -y^{2-k} d/dy(y^k f'(y))"""
    fp = np.gradient(f, y, axis=0)
    ykfp = (y**k)[:, None] * fp
    d_ykfp = np.gradient(ykfp, y, axis=0)
    return -(y**(2-k))[:, None] * d_ykfp

def pet_norm(f, y, k):
    """||f||_{L²(dμ_k)}"""
    w = y**(k-2)
    dy = np.gradient(y)
    return np.sqrt(np.sum(f**2 * w[:, None] * dy[:, None]))

def spectral_decompose(f, y, k, n_modes=8):
    """Project onto Neumann cosines in log-coordinates."""
    t = np.log(y + 1e-15)
    L = t[-1] - t[0]
    a = t[0]
    w = y**(k-2)
    dy = np.gradient(y)
    energies = []
    for n in range(n_modes):
        phi = np.cos(n * np.pi * (t - a) / L)
        num = np.sum(f * phi[:, None] * w[:, None] * dy[:, None], axis=0)
        den = np.sum(phi**2 * w * dy)
        cn = num / (den + 1e-15)
        energies.append(np.sum(cn**2))
    energies = np.array(energies)
    return energies / (np.sum(energies) + 1e-15)

def plancherel_density(xi, k):
    return np.abs(G(k/2 + 1j*xi))**2 / G(k)

# --- Run experiment ---

all_results = {}

for model_name in MODELS:
    print(f"\n{'='*70}")
    print(f"MODEL: {model_name}")
    print(f"{'='*70}")
    
    from transformers import AutoTokenizer, AutoModelForCausalLM
    
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.float16,
        device_map="auto",
    )
    model.eval()
    
    model_results = {}
    
    for prompt_name, prompt_text in PROMPTS.items():
        print(f"\n--- Prompt: {prompt_name} ({len(prompt_text)} chars) ---")
        
        inputs = tokenizer(prompt_text, return_tensors="pt",
                          max_length=512, truncation=True)
        inputs = {k_: v.to(model.device) for k_, v in inputs.items()}
        
        with torch.no_grad():
            outputs = model(**inputs, output_hidden_states=True)
        
        hidden = [h.squeeze(0).float().cpu().numpy()
                  for h in outputs.hidden_states]
        n_layers = len(hidden) - 1
        seq_len = hidden[0].shape[0]
        d_model = hidden[0].shape[1]
        
        positions = np.arange(seq_len) / seq_len
        y = np.exp(-ALPHA * (1.0 - positions))
        y = np.clip(y, 1e-4, 1.0)
        L = np.log(y[-1] / y[0])
        
        print(f"  Layers: {n_layers}, Seq: {seq_len}, Dim: {d_model}, L: {L:.2f}")
        
        # ================================================================
        # TEST 1: Harmonicity by layer (scan k)
        # ================================================================
        best_k, best_reduction = None, 0
        harmonicity_curves = {}
        
        for k in K_SCAN:
            ratios = []
            for ell in range(n_layers + 1):
                Lx = recency_laplacian(hidden[ell], y, k)
                r = pet_norm(Lx, y, k) / (pet_norm(hidden[ell], y, k) + 1e-15)
                ratios.append(float(r))
            reduction = 1 - ratios[-1] / ratios[0]
            harmonicity_curves[f"{k:.2f}"] = ratios
            if reduction > best_reduction:
                best_reduction = reduction
                best_k = k
                best_curve = ratios
        
        print(f"\n  TEST 1 — Harmonicity:")
        print(f"    Best k = {best_k:.2f}")
        print(f"    Initial: {best_curve[0]:.4f}")
        print(f"    Final:   {best_curve[-1]:.4f}")
        print(f"    Min:     {min(best_curve):.4f} (layer {best_curve.index(min(best_curve))})")
        print(f"    Reduction: {best_reduction*100:.1f}%")
        
        verdict1 = "PASS" if best_reduction > 0.3 else ("WEAK" if best_reduction > 0.1 else "FAIL")
        print(f"    Verdict: {verdict1}")
        
        # ================================================================
        # TEST 2: Spectral content of layer updates
        # ================================================================
        low_fracs = []
        for ell in range(1, n_layers + 1):
            delta = hidden[ell] - hidden[ell-1]
            fracs = spectral_decompose(delta, y, best_k, N_MODES)
            low_fracs.append(float(fracs[0] + fracs[1]))
        
        avg_low = np.mean(low_fracs)
        print(f"\n  TEST 2 — Spectral concentration:")
        print(f"    Avg energy in modes 0-1: {avg_low*100:.1f}%")
        verdict2 = "PASS" if avg_low > 0.6 else ("WEAK" if avg_low > 0.4 else "FAIL")
        print(f"    Verdict: {verdict2}")
        
        # ================================================================
        # TEST 3: Maximum principle
        # ================================================================
        final = hidden[-1]
        norms = np.linalg.norm(final, axis=1)
        max_pos = int(np.argmax(norms))
        pos0_rank = int(np.sum(norms >= norms[0]))
        
        print(f"\n  TEST 3 — Maximum principle:")
        print(f"    Max norm at position: {max_pos} (of {seq_len})")
        print(f"    Position 0 rank: {pos0_rank} of {seq_len}")
        print(f"    Ratio pos0/mean: {norms[0]/np.mean(norms):.3f}")
        verdict3 = "PASS" if max_pos <= 3 else ("WEAK" if pos0_rank <= 5 else "FAIL")
        print(f"    Verdict: {verdict3}")
        
        # ================================================================
        # TEST 4: Plancherel profile match
        # ================================================================
        mid = n_layers // 2
        fracs_mid = spectral_decompose(hidden[mid], y, best_k, N_MODES)
        xi = np.array([n * np.pi / L for n in range(N_MODES)])
        plancherel = np.array([plancherel_density(x, best_k) for x in xi])
        plancherel /= plancherel[0]
        fracs_norm = fracs_mid / (fracs_mid[0] + 1e-15)
        
        valid = (fracs_norm > 1e-8) & (plancherel > 1e-8)
        if np.sum(valid) > 2:
            corr = float(np.corrcoef(
                np.log(fracs_norm[valid] + 1e-15),
                np.log(plancherel[valid] + 1e-15)
            )[0, 1])
        else:
            corr = 0.0
        
        print(f"\n  TEST 4 — Plancherel profile:")
        print(f"    Log-correlation: {corr:.4f}")
        verdict4 = "PASS" if corr > 0.85 else ("WEAK" if corr > 0.6 else "FAIL")
        print(f"    Verdict: {verdict4}")
        
        # ================================================================
        # Store results
        # ================================================================
        model_results[prompt_name] = {
            "n_layers": n_layers,
            "seq_len": seq_len,
            "d_model": d_model,
            "best_k": float(best_k),
            "test1_harmonicity_reduction": float(best_reduction),
            "test1_curve": best_curve,
            "test1_verdict": verdict1,
            "test2_avg_low_mode_fraction": float(avg_low),
            "test2_per_layer": low_fracs,
            "test2_verdict": verdict2,
            "test3_max_position": max_pos,
            "test3_pos0_rank": pos0_rank,
            "test3_verdict": verdict3,
            "test4_plancherel_correlation": corr,
            "test4_measured_profile": fracs_norm.tolist(),
            "test4_plancherel_profile": plancherel.tolist(),
            "test4_verdict": verdict4,
        }
        
        verdicts = [verdict1, verdict2, verdict3, verdict4]
        passes = sum(1 for v in verdicts if v == "PASS")
        weaks = sum(1 for v in verdicts if v == "WEAK")
        print(f"\n  OVERALL: {passes}/4 PASS, {weaks}/4 WEAK")
    
    all_results[model_name] = model_results
    del model, tokenizer
    torch.cuda.empty_cache()

# ================================================================
# Save results
# ================================================================
results_file = {
    "timestamp": datetime.now().isoformat(),
    "framework": "Mock modular form harmonicity test v1",
    "author": "J.Z.B. Fitch",
    "models": all_results,
}

with open("harmonicity_results.json", "w") as f:
    json.dump(results_file, f, indent=2, default=str)

print("\n" + "=" * 70)
print("Results saved to harmonicity_results.json")
print("=" * 70)
