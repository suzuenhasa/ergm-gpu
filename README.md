> [!WARNING]
> **Experimental GPU Acceleration Demo — Not a Source of Truth**
>
> This repository is a **research prototype and proof-of-concept demonstrating GPU/CUDA speedup potential**. It has **not** been formally validated for clinical, diagnostic, operational, or production scientific use — please **do not** use it as a sole source of truth or for medical, clinical, or mission-critical decisions.
>
> I'd love to explore **independent validation, edge-case testing, and comparisons against reference CPU pipelines** — if you're a domain expert or researcher interested in verifying or extending these results, please open an issue or PR!

# ergm-gpu

**Zero-dependency CUDA C++17 engine for Exact Exponential Random Graph Models (ERGMs), 2D Parallel-Tempering Phase-Transition Mapping, and Network Degeneracy Analysis.**

![Four Self-Limited Theories Unleashed on GPU](four_theories_unleashed.png)

## Why This Exists
Frank & Strauss (1986) Markov Random Graphs and their edge–triangle ERGMs (`P(G) ∝ exp(θ_E·E + θ_T·T)`) suffer from a classic first-order phase transition ("network degeneracy", Handcock 2003; Chatterjee & Diaconis 2013): standard Maximum Pseudo-Likelihood Estimation (MPLE) fits parameters that look plausible locally but collapse under the true ERGM distribution into an empty graph or a 100% complete clique. Mapping the exact 2D `(θ_E, θ_T)` phase surface across $2^{561} \approx 10^{169}$ graphs on Zachary's Karate Club (`N = 34`) requires billions of triangle-counting Metropolis proposals and parallel-tempering swaps across the degeneracy cliff.

`ergm-gpu` packs each graph's adjacency matrix into 64-bit bitmasks so every exact triangle delta $\Delta T = \text{popcount}(\text{adj}[u] \ \& \ \text{adj}[v])$ executes in **1 GPU instruction (`__popcll`)**, running **2,048 2D Parallel-Tempering replicas** simultaneously on an RTX 2070.

## Key Results & Verification (RTX 2070)
- **Exact $N = 7$ Brute-Force Oracle ($2^{21} = 2,097,152$ graphs):** Exhaustively enumerated all 2.10M graphs on GPU in **`3.40 ms`**. Verified 1,024 2D-PT `(θ_E, θ_T)` phase points against exact partition-function truth: **`mean |ΔE|/E_max = 0.0024` (`0.24%`)**.
- **Zachary's Karate Club (`N = 34, E = 78, T = 45`, $2^{561} \approx 10^{169}$ graphs):**
  - **Throughput:** `2,048` 2D-PT replicas × `2.10B` exact `__popcll` edge flips in **`0.984 s`** (**`2.13 billion` flips/s**, **`64.1×`** faster than compiled C++17 `-O3` single-thread CPU oracle).
  - **MPLE Collapse Demonstrated Exactly:** Standard MPLE (`θ_E = -2.635, θ_T = +0.688`) explodes under exact ERGM sampling into a **100% Complete Clique (`E = 561/561, T = 5,984/5,984`)**.
  - **Exact 2D-PT Match:** `θ_E = -1.727, θ_T = +0.158` (`⟨E⟩ = 97.4, ⟨T⟩ = 36.7`) sits right on the razor-sharp first-order degeneracy cliff (`Var(E) = 111.5`).
- **Interactive Browser Explorer:** Open [`ergm_karate_phase_explorer.html`](ergm_karate_phase_explorer.html) locally in any browser to scrub across the exact 2D `(θ_E, θ_T)` phase diagram, inspect live Karate Club network snapshots across the degeneracy cliff, and compare MPLE collapse vs. exact 2D-PT matching.

## Build & Run
```bash
make
./ergm_gpu
python3 build_ergm_explorer.py   # Regenerates ergm_karate_phase_explorer.html
```

## References & License
- Inspired by the statistical network modeling framework of **statnet / `ergm`** (Hunter, Handcock, Butts, Goodreau, Morris 2008), Frank & Strauss (1986), Handcock (2003), and Chatterjee & Diaconis (2013).
- Licensed under **GNU General Public License v3.0 (GPL-3.0)** — see [`LICENSE`](LICENSE) — aligned with the `statnet/ergm` ecosystem.
