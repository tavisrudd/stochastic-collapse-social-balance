# Stochastic Collapse into Social Isolates in Structural Balance Dynamics

[![DOI](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.25539202-blue.svg)](https://doi.org/10.5281/zenodo.25539202) · Originally published 2026-12-22 ([10.5281/zenodo.25539203](https://doi.org/10.5281/zenodo.25539203))

Tavis Rudd · December 2026

[Manuscript (PDF)](https://tavisrudd.github.io/stochastic-collapse-social-balance/main.pdf) · [TeX source](main.tex) · [Build and verification](#build-and-verification)

In the deterministic normalized pure-influence structural balance flow Z' = off(Z²) − tr(Z³) Z on the unit Frobenius sphere S_n ⊂ Sym₀(n) (n ≥ 4), Lebesgue-almost every initial condition converges to two-faction structural balance, while switching-invariant isolated-node subspaces {Z₁ⱼ = 0} are unstable saddles. We prove that multiplicative triad noise reverses this local stability and turns single-triangle isolate states Z_△ = E Z_{1₃} E ⊕ 0_{n−3} (leaving n − 3 social isolates) into strict local stochastic attractors, driving 100% empirical collapse from generic starts in the tested attracting parameter regimes.

We establish four results:
1. **Continuous-time Itô-projected SDE:** Adding independent Brownian noise σ V_τ(Z) dW_τ to each triangle τ ∈ C(n, 3) with Itô spherical projection makes every balanced single-triangle state Z_△ an exact stochastic fixed point with exact tangential Lyapunov exponent Λ_T = −2/√6 − σ²/3 < 0 for all σ ≥ 0. A computer-free Khasminskii proof establishes Λ_N(σ) ≤ C₀ − (7/384)σ² → −∞ uniformly over all invariant measures on RP², proving that Z_△ becomes a strict local stochastic attractor for sufficiently large σ (formal small-σ APW slope −7/36; numerical threshold σ_c⁺ ≈ 1.419).
2. **Exact Stratonovich effective potential and anti-balanced stabilization:** Because each V_τ is a Riemannian gradient field, the Stratonovich equivalent of the Itô-projected SDE is noisy gradient ascent on F_eff(Z) = (1/3) tr(Z³) − (σ²/4) ∑_τ ‖V_τ(Z)‖_F², whereas the pure Stratonovich SDE shifts the normal exponent by +σ²/4 (proved strictly positive for σ > 3^{1/2} 6^{1/4}, with formal small-σ expansion c₃ + σ²/18 + O(σ⁴) > 0, and observed positive throughout). Anti-balanced triangles −Z_△ also become locally attracting at large σ (numerically above σ_c⁻ ≈ 2.603 > 24^{1/4}), numerically yielding three stability regimes for ±Z_△.
3. **Discrete Bernoulli-masked Euler and projective dichotomy:** Under tangent-space stochastic Euler with i.i.d. triangle-symmetric Bernoulli masking B_τ ~ Bern(p)/p, Z_△ is an exact stochastic fixed point with Λ_T = p log|1 − 2η/(p√6)| < 0 on (0, p√6) and Λ_N(η, p) → −∞ as η → p√6⁻, collapsing 100% of uniform random starts—and 100% of starts directly at full structural balance Z_{1_n}—to Z_△ across n ∈ {4, 5, 6}. By contrast, projective normalization Z_{t+1} = unit(Z_t + η M_t(Z_t)) exhibits 0/15 collapse from uniform random starts at each n ∈ {4, 5, 6}.
4. **Incomplete graphs, asymmetric obstruction, and 4-cycle balance:** Normal contraction on any finite simple graph containing a triangle is classified exactly by vertex degree d_a ∈ {0, 1, 2, 3} into the triangle (with d_a = 2 giving exact exponent −σ²/6 and σ_c⁺ = 0); discrete asymmetric flows resist collapse on ((2/3)p√6, p√6) via an unstable cyclic skew mode; and 4-tuple-masked 4-cycle balance becomes locally attracting on K₄ ⊕ 0_{n−4} as η → 6p⁻.

## Build and verification

- Build and check manuscript: `make update` (or `make check` after building).
- Replay numerical verification:
  `uv run --no-project --with numpy python verification/verify.py`

## AI assistance

This project was developed with extensive assistance from OpenAI Codex and
Anthropic Claude. Under the author's direction, the systems assisted with
proof exploration, literature research, exact computation, verification,
and manuscript drafting and revision. The author checked the resulting
arguments, computations, code, and cited sources, reviewed and edited all
AI-assisted material, and assumes responsibility for all content.

## Citation

Tavis Rudd, *Stochastic Collapse into Social Isolates in Structural Balance Dynamics*, December 2026. DOI: [10.5281/zenodo.25539202](https://doi.org/10.5281/zenodo.25539202).

## License

Creative Commons Attribution 4.0 International. See `LICENSE`.
