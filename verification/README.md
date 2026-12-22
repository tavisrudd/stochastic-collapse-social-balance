# Verification package for *Stochastic Collapse into Social Isolates in Structural Balance Dynamics*

This directory contains an independent numerical verification script (`verify.py`) checking the main analytical identities, Lyapunov exponents, and nonlinear collapse claims in `main.tex`.

## Replay

From the paper root directory:

```bash
uv run --no-project --with numpy python verification/verify.py
```

Verify file integrity against `MANIFEST.sha256`:

```bash
(cd verification && sha256sum -c MANIFEST.sha256)
```

## Checks performed

1. **Theorem 1.1 (`thm:ito-sde-collapse`):** Exact generator identity $\mathcal L_{\mathrm{off}}(e_2) = 2 - 18e_2 + 48e_2^2 - 48e_3$, pointwise Khasminskii bound $\le -7/64$, and variational constants $C_0 \approx c_3, C_0^- \approx 0.827$ on $20{,}000$ unit vectors ($< 10^{-6}$); cross-check of Khasminskii integral against direct log-norm estimator at $\sigma = 1.6$; small-$\sigma$ APW slope $-7/36$; ensemble ($M = 2000$) point estimate and bracket for $\sigma_c^+ \in (1.40, 1.45)$; full nonlinear It\^o-projected SDE at $n = 4, 5, 6$ ($0/10$ collapse at $\sigma = 1.0$, $10/10$ balanced $+Z_\triangle$ collapse at $\sigma = 2.3$, and $10/10$ $\pm Z_\triangle$ collapse with genuine coexistence at $\sigma = 4.0$).
2. **Proposition 1.2 (`prop:ito-strat-three-phase`):** Exact Riemannian gradient identity $\sum_\tau (DV_\tau[V_\tau])_{\mathrm{tang}} = \frac{1}{2}\nabla_{\mathcal S}\sum_\tau \|V_\tau\|_F^2$ on $\mathcal S_4$ ($< 10^{-6}$); pure Stratonovich normal exponent strictly positive across $\sigma \in \{0.5, 1, 1.5, 2, 3\}$ and $\Lambda_N^{\mathrm{Strat}}(20)/20^2 \in (0.15, 0.18)$; anti-balanced $-Z_\triangle$ ensemble ($M = 2000$) point estimate and bracket for $\sigma_c^- \in (2.55, 2.66)$.
3. **Theorem 1.3 (`thm:discrete-bernoulli-collapse`):** Exact stochastic fixed point $Z_\triangle$; exact APW rational formulas $\kappa_{\mathrm{tang,tri}}(m)$ and $\kappa_{\mathrm{proj,tri}}(m)$ for $m = 3, 4, 5$ plus direct frozen-clique cocycle simulation at $m = 3, p = 0.5, \eta = 0.04$; full nonlinear tangent-Euler collapse onto genuine balanced triangles $E Z_{\mathbf{1}_3} E \oplus 0_{n-3}$ ($10/10$ random and $10/10$ balanced starts at $n = 4, 5, 6$) vs.\ $0/15$ projective random starts at $n = 4, 5, 6$.
4. **Corollary 1.4(1) (`cor:incomplete-and-4cycle`, incomplete graphs):** $10/10$ collapse onto genuine balanced triangles on $K_4 - e$, $W_5 = K_1 + C_5$, and $K_5 - e$, plus direct generic-start ensemble simulations of the $d_a = 2$ normal cocycle in continuous time ($-\frac{1}{6}\sigma^2$) and discrete time ($p(1-p)\log|1 - \frac{\eta^2}{6p^2}|$).
5. **Corollary 1.4(2)--(3) (asymmetric obstruction & $4$-cycle balance):** Asymmetric cyclic skew multiplier $1 - \frac{3\eta}{p\sqrt{6}}$ verified directly from the nonlinear asymmetric map $M_t(X)$ and $0/10$ collapse at $n = 4, p = 0.2, \eta = 0.48$; nonlinear $4$-cycle exact fixed point $Z_{\mathbf{1}_4} \oplus 0_1$, symmetric $5\times 5$ tangent Jacobian ($\|J - J\tp\|_F < 10^{-6}$, eigenvalues $-\frac{1}{3}$ multiplicity $3$, $-\frac{1}{6}$ multiplicity $2$), and negative $\Lambda_T, \Lambda_N$ at $n = 5, p = 0.2, \eta = 1.176$.
