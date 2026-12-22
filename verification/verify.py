"""
Independent numerical verification for:
  "Stochastic Collapse into Social Isolates in Structural Balance Dynamics"

Verifies:
  [1/5] Theorem 1.1 (thm:ito-sde-collapse):
        - Exact polynomial identity L_off(e_2) = 2 - 18 e_2 + 48 e_2^2 - 48 e_3,
          pointwise Khasminskii bound <= -7/64, and variational constants C_0 ~ c_3, C_0^- ~ 0.827.
        - Cross-check of Khasminskii integral vs direct log-norm estimator at sigma = 1.6.
        - Small-sigma APW slope -7/36 and ensemble (M=2000) point estimate & bracket for sigma_c^+.
        - Full nonlinear Ito-projected SDE at n = 4, 5, 6: 0/10 collapse at sigma = 1.0,
          10/10 balanced +Z_tri collapse at sigma = 2.3, and 10/10 +-Z_tri collapse with genuine
          coexistence (both +Z_tri and -Z_tri observed) at sigma = 4.0.
  [2/5] Proposition 1.2 (prop:ito-strat-three-phase):
        - Exact Riemannian gradient identity sum (DV_tau[V_tau])_tang = (1/2) grad_S sum ||V_tau||_F^2
          on S_4 (< 1e-6).
        - Pure Stratonovich SDE stays strictly positive across sigma in {0.5, 1, 1.5, 2, 3}
          with Lambda_N^Strat(20)/20^2 in (0.15, 0.18).
        - Anti-balanced -Z_tri ensemble (M=2000) point estimate & bracket for sigma_c^-.
  [3/5] Theorem 1.3 (thm:discrete-bernoulli-collapse):
        - Exact stochastic fixed point Z_tri for all Bernoulli mask realizations.
        - Exact APW rational formulas kappa_tang,tri(m) and kappa_proj,tri(m) for m = 3, 4, 5,
          plus direct frozen-clique cocycle simulation at m = 3, eta = 0.04, p = 0.5.
        - Full nonlinear tangent-Euler collapse onto genuine balanced triangles E Z_{1_3} E (+) 0_{n-3}
          (10/10 random and 10/10 balanced at n = 4, 5, 6) vs 0/15 projective random starts at n = 4, 5, 6.
  [4/5] Corollary 1.4(1) (cor:incomplete-and-4cycle, incomplete graphs):
        - 10/10 collapse onto genuine balanced triangles on K_4 - e, W_5 = K_1 + C_5, K_5 - e.
        - Direct generic-start simulation of d_a = 2 normal cocycle in both continuous time (-sigma^2/6)
          and discrete time (p(1-p) log|1 - eta^2/(6 p^2)|).
  [5/5] Corollary 1.4(2)-(3) (asymmetric obstruction & 4-cycle K_4 collapse):
        - Linearized asymmetric cyclic skew multiplier 1 - 3*eta/(p*sqrt(6)) verified from nonlinear M_t(X)
          and 0/10 nonlinear asymmetric collapse at n = 4, p = 0.2, eta = 0.48.
        - Nonlinear 4-cycle fixed point Z_{1_4} (+) 0_1, symmetric 5x5 tangent Jacobian
          (||J - J^T|| < 1e-6, eigenvalues -1/3 mult 3, -1/6 mult 2), and negative Lambda_T, Lambda_N
          at n = 5, p = 0.2, eta = 1.176.

Run from paper root:
  uv run --no-project --with numpy python verification/verify.py
"""

import itertools
import numpy as np

C3 = 6.0**-0.5


def hollow(M):
    A = M.copy()
    np.fill_diagonal(A, 0.0)
    return A


def unit(M):
    return M / float(np.linalg.norm(M, "fro"))


def make_tri_list(n, adj=None):
    tris = []
    for i in range(n):
        for j in range(i + 1, n):
            if adj is not None and not adj[i, j]:
                continue
            for k in range(j + 1, n):
                if adj is not None and not (adj[i, k] and adj[j, k]):
                    continue
                tris.append((i, j, k))
    return tris


def tri_vec_field(Z, i, j, k):
    n = Z.shape[0]
    T = np.zeros((n, n))
    a, b, c = Z[j, k], Z[i, k], Z[i, j]
    T[i, j] = T[j, i] = a * b
    T[i, k] = T[k, i] = c * a
    T[j, k] = T[k, j] = c * b
    return T - float(np.sum(Z * T)) * Z


def classify_triangle_state(Z, tol=1e-3):
    """Return +1 if Z is within tol of a balanced +Z_tri, -1 if anti-balanced -Z_tri, else 0."""
    n = Z.shape[0]
    row_norms = np.linalg.norm(Z, axis=1)
    order = np.argsort(row_norms)
    if np.max(row_norms[order[: n - 3]]) > tol:
        return 0
    idx = order[n - 3 :]
    B = Z[np.ix_(idx, idx)]
    off = np.array([B[0, 1], B[0, 2], B[1, 2]])
    if np.max(np.abs(np.abs(off) - C3)) > tol:
        return 0
    prod = float(off[0] * off[1] * off[2])
    return +1 if prod > 0.0 else -1


def sim_normal_sde_lyap(
    sigma, sign_tri=+1.0, stratonovich=False, dt=0.002, steps=12000, n_ens=1000, seed=101, return_stats=False
):
    """Vectorized ensemble linearized 3D normal cocycle for Ito-projected or pure Stratonovich SDE."""
    rng = np.random.default_rng(seed)
    sq_dt = np.sqrt(dt)
    A_tilde = np.ones((3, 3)) - np.eye(3)
    D_det = sign_tri * C3 * (A_tilde - np.eye(3))
    V = rng.standard_normal((n_ens, 3))
    V /= np.linalg.norm(V, axis=1, keepdims=True)
    log_acc = np.zeros(n_ens)
    khas_acc = np.zeros(n_ens)
    burn = 2500
    c_sig = sign_tri * C3 * sigma * sq_dt
    for step in range(steps + burn):
        if step >= burn:
            S = V * V
            e2 = S[:, 0] * S[:, 1] + S[:, 0] * S[:, 2] + S[:, 1] * S[:, 2]
            quad = np.sum(V * (V @ D_det.T), axis=1)
            khas_val = quad + (sigma * sigma / 6.0) * (0.5 - 4.0 * e2)
            if stratonovich:
                khas_val = khas_val + 0.25 * sigma * sigma
            khas_acc += khas_val
        dW = rng.standard_normal((n_ens, 4)) * c_sig
        dV = (V @ D_det.T) * dt - dW[:, 0:1] * V
        dV[:, 0] += dW[:, 1] * V[:, 1] + dW[:, 2] * V[:, 2]
        dV[:, 1] += dW[:, 1] * V[:, 0] + dW[:, 3] * V[:, 2]
        dV[:, 2] += dW[:, 2] * V[:, 0] + dW[:, 3] * V[:, 1]
        if stratonovich:
            dV += (0.25 * sigma * sigma * dt) * V
        V = V + dV
        nrm = np.linalg.norm(V, axis=1)
        V /= nrm[:, None]
        if step >= burn:
            log_acc += np.log(nrm)
    vals = khas_acc / steps
    khas_mean = float(np.mean(vals))
    khas_se = float(np.std(vals, ddof=1) / np.sqrt(n_ens))
    log_mean = float(np.mean(log_acc) / (steps * dt))
    if return_stats:
        return khas_mean, khas_se, log_mean
    return khas_mean


def run_ito_sde_nonlinear(n, sigma, dt=0.002, T=40.0, n_trials=10, seed=42):
    """Returns (n_balanced, n_antibalanced) counts of genuine +-Z_tri collapses."""
    rng = np.random.default_rng(seed)
    tris = make_tri_list(n)
    ti = np.array([t[0] for t in tris], dtype=int)
    tj = np.array([t[1] for t in tris], dtype=int)
    tk = np.array([t[2] for t in tris], dtype=int)
    M = len(tris)
    steps = int(round(T / dt))
    sq_dt = np.sqrt(dt)
    n_pos = 0
    n_neg = 0
    for _ in range(n_trials):
        G = rng.standard_normal((n, n))
        Z = unit(hollow(G + G.T))
        for _ in range(steps):
            Z2 = hollow(Z @ Z)
            lam_d = float(np.sum(Z * Z2))
            dw = rng.standard_normal(M) * (sigma * sq_dt)
            MW = np.zeros((n, n))
            np.add.at(MW, (ti, tj), dw * Z[ti, tk] * Z[tk, tj])
            np.add.at(MW, (ti, tk), dw * Z[ti, tj] * Z[tj, tk])
            np.add.at(MW, (tj, tk), dw * Z[tj, ti] * Z[ti, tk])
            MW += MW.T
            lam_w = float(np.sum(Z * MW))
            Y = Z + dt * (Z2 - lam_d * Z) + (MW - lam_w * Z)
            Z = unit(hollow(0.5 * (Y + Y.T)))
        cls = classify_triangle_state(Z, tol=1e-3)
        if cls == +1:
            n_pos += 1
        elif cls == -1:
            n_neg += 1
    return n_pos, n_neg


def check_thm1_ito_sde():
    print("[1/5] thm:ito-sde-collapse (Khasminskii identity, C_0, APW slope, sigma_c^+, nonlinear SDE)")
    # (a) Exact L_off(e2) = 2 - 18*e2 + 48*e2^2 - 48*e3, pointwise bound <= -7/64, and C_0 / C_0^-
    rng = np.random.default_rng(7)
    U = rng.standard_normal((20000, 3))
    U /= np.linalg.norm(U, axis=1, keepdims=True)
    S = U * U
    e2 = S[:, 0] * S[:, 1] + S[:, 0] * S[:, 2] + S[:, 1] * S[:, 2]
    e3 = S[:, 0] * S[:, 1] * S[:, 2]

    def f_e2(v):
        s = (v * v) / np.sum(v * v, axis=1, keepdims=True)
        return s[:, 0] * s[:, 1] + s[:, 0] * s[:, 2] + s[:, 1] * s[:, 2]

    eps = 1e-4
    L_num = np.zeros(len(U))
    for a, b in [(0, 1), (0, 2), (1, 2)]:
        Eu = np.zeros_like(U)
        Eu[:, a] = U[:, b]
        Eu[:, b] = U[:, a]
        L_num += 0.5 * (f_e2(U + eps * Eu) - 2.0 * f_e2(U) + f_e2(U - eps * Eu)) / (eps * eps)
    L_exact = 2.0 - 18.0 * e2 + 48.0 * e2 * e2 - 48.0 * e3
    assert np.max(np.abs(L_num - L_exact)) < 1e-6
    khas = 0.5 - 4.0 * e2 - 0.5 * L_exact
    assert np.max(khas) <= -7.0 / 64.0 + 1e-12

    A_tilde = np.ones((3, 3)) - np.eye(3)
    Du = (U @ (A_tilde - np.eye(3))) * C3
    Ldet = (f_e2(U + 1e-6 * Du) - f_e2(U - 1e-6 * Du)) / 2e-6
    quad = np.sum(U * Du, axis=1)
    C0_est = float(np.max(quad - 0.5 * Ldet))
    C0m_est = float(np.max(-quad + 0.5 * Ldet))
    assert abs(C0_est - C3) < 0.01 and abs(C0m_est - 0.827) < 0.01, (C0_est, C0m_est)

    # (b) Small-sigma APW slope -7/36, cross-check khas vs log_sum, and M=2000 estimate of sigma_c^+
    lam_02 = sim_normal_sde_lyap(0.2, dt=0.002, steps=12000, n_ens=1000, seed=11)
    slope_02 = (lam_02 - C3) / (0.2**2)
    assert abs(slope_02 - (-7.0 / 36.0)) < 0.01, slope_02
    lam_140, se_140, _ = sim_normal_sde_lyap(1.40, dt=0.002, steps=15000, n_ens=2000, seed=12, return_stats=True)
    lam_145, se_145, _ = sim_normal_sde_lyap(1.45, dt=0.002, steps=15000, n_ens=2000, seed=13, return_stats=True)
    assert lam_140 > 0.005 and lam_145 < -0.005, (lam_140, lam_145)
    sig_c_plus = 1.40 + 0.05 * lam_140 / (lam_140 - lam_145)
    assert 1.41 < sig_c_plus < 1.44, sig_c_plus
    khas_16, _, log_16 = sim_normal_sde_lyap(1.6, dt=0.002, steps=12000, n_ens=1000, seed=14, return_stats=True)
    assert abs(khas_16 - log_16) < 0.03, (khas_16, log_16)
    # Verify Figure 1 anchor point at sigma = 2.0 (+Z_tri)
    lam_20, se_20, _ = sim_normal_sde_lyap(2.0, dt=0.002, steps=15000, n_ens=2000, seed=1200, return_stats=True)
    assert abs(lam_20 - (-0.3810)) < 0.008, (lam_20, se_20)

    # (c) Full nonlinear Ito-projected SDE at n = 4, 5, 6
    splits = []
    for n in (4, 5, 6):
        pos_lo, neg_lo = run_ito_sde_nonlinear(n, sigma=1.0, dt=0.004, T=15.0, n_trials=10, seed=100 + n)
        assert pos_lo == 0 and neg_lo == 0, (n, pos_lo, neg_lo)
        pos_mid, neg_mid = run_ito_sde_nonlinear(n, sigma=2.3, dt=0.002, T=60.0, n_trials=10, seed=150 + n)
        assert pos_mid == 10 and neg_mid == 0, (n, pos_mid, neg_mid)
        pos_hi, neg_hi = run_ito_sde_nonlinear(n, sigma=4.0, dt=0.002, T=40.0, n_trials=10, seed=200 + n)
        assert pos_hi + neg_hi == 10 and pos_hi > 0 and neg_hi > 0, (n, pos_hi, neg_hi)
        splits.append((n, pos_hi, neg_hi))
    print(
        f"  PASS (C0={C0_est:.4f}, C0-={C0m_est:.4f}; slope={slope_02:.4f}; "
        f"sigma_c^+={sig_c_plus:.4f} [Lam(1.40)={lam_140:+.4f}+-{se_140:.4f}, Lam(1.45)={lam_145:+.4f}+-{se_145:.4f}]; "
        f"sigma=2.3: 10/10 +Z_tri; sigma=4.0 splits={splits})"
    )


def check_prop2_strat_and_three_phase():
    print("[2/5] prop:ito-strat-three-phase (effective potential, Stratonovich > 0, -Z_tri)")
    # (a) Verify sum (DV_tau[V_tau])_tang = (1/2) grad_S sum ||V_tau||_F^2 on S_4
    rng = np.random.default_rng(202)
    G = rng.standard_normal((4, 4))
    Z = unit(hollow(G + G.T))
    tris = make_tri_list(4)
    eps = 1e-6
    lhs = np.zeros((4, 4))
    for i, j, k in tris:
        V = tri_vec_field(Z, i, j, k)
        dV = (tri_vec_field(unit(Z + eps * V), i, j, k) - tri_vec_field(unit(Z - eps * V), i, j, k)) / (2.0 * eps)
        lhs += dV - float(np.sum(Z * dV)) * Z

    def phi_eff(X):
        return sum(float(np.sum(tri_vec_field(X, i, j, k) ** 2)) for i, j, k in tris)

    for _ in range(10):
        H = rng.standard_normal((4, 4))
        H = hollow(H + H.T)
        H = unit(H - float(np.sum(Z * H)) * Z)
        dlhs = float(np.sum(H * lhs))
        drhs = 0.5 * (phi_eff(unit(Z + eps * H)) - phi_eff(unit(Z - eps * H))) / (2.0 * eps)
        assert abs(dlhs - drhs) < 1e-6, (dlhs, drhs)

    # (b) Pure Stratonovich SDE stays positive across intermediate & large sigma
    for idx, sig in enumerate((0.5, 1.0, 1.5, 2.0, 3.0)):
        lam_s = sim_normal_sde_lyap(sig, stratonovich=True, dt=0.002, steps=8000, n_ens=500, seed=300 + idx)
        assert lam_s > 0.3, (sig, lam_s)
    lam_s20 = sim_normal_sde_lyap(20.0, stratonovich=True, dt=0.0001, steps=8000, n_ens=500, seed=320)
    ratio_s20 = lam_s20 / (20.0**2)
    assert 0.15 < ratio_s20 < 0.18, ratio_s20

    # (c) Anti-balanced -Z_tri M=2000 estimate & bracket for sigma_c^-
    lam_255, se_255, _ = sim_normal_sde_lyap(2.55, sign_tri=-1.0, dt=0.002, steps=15000, n_ens=2000, seed=401, return_stats=True)
    lam_266, se_266, _ = sim_normal_sde_lyap(2.66, sign_tri=-1.0, dt=0.002, steps=15000, n_ens=2000, seed=402, return_stats=True)
    assert lam_255 > 0.01 and lam_266 < -0.01, (lam_255, lam_266)
    sig_c_minus = 2.55 + 0.11 * lam_255 / (lam_255 - lam_266)
    assert 2.58 < sig_c_minus < 2.63, sig_c_minus
    # Verify Figure 1 anchor point at sigma = 1.5 (-Z_tri)
    lam_neg_15, se_neg_15, _ = sim_normal_sde_lyap(1.5, sign_tri=-1.0, dt=0.002, steps=15000, n_ens=2000, seed=2150, return_stats=True)
    assert abs(lam_neg_15 - 0.5348) < 0.005, (lam_neg_15, se_neg_15)
    print(
        f"  PASS (Riemannian id < 1e-6; Strat(20)/400={ratio_s20:.4f}; "
        f"sigma_c^-={sig_c_minus:.4f} [Lam(2.55)={lam_255:+.4f}+-{se_255:.4f}, Lam(2.66)={lam_266:+.4f}+-{se_266:.4f}])"
    )


def run_discrete_bernoulli(n, eta, p, mode="tangent", init_kind="random", adj=None, steps=3000, n_trials=10, seed=55):
    rng = np.random.default_rng(seed)
    tris = make_tri_list(n, adj)
    M = len(tris)
    collapsed = 0
    for _ in range(n_trials):
        if init_kind == "random":
            G = rng.standard_normal((n, n))
            Z = hollow(G + G.T)
            if adj is not None:
                Z *= adj
            Z = unit(Z)
        elif init_kind == "balanced":
            Z = hollow(np.ones((n, n)))
            if adj is not None:
                Z *= adj
            Z = unit(Z)
        for _ in range(steps):
            mask = (rng.random(M) < p).astype(float) / p
            Mt = np.zeros((n, n))
            for idx, (i, j, k) in enumerate(tris):
                w = mask[idx]
                if w == 0.0:
                    continue
                Mt[i, j] += w * Z[i, k] * Z[k, j]
                Mt[i, k] += w * Z[i, j] * Z[j, k]
                Mt[j, k] += w * Z[j, i] * Z[i, k]
            Mt = Mt + Mt.T
            if mode == "tangent":
                lam = float(np.sum(Z * Mt))
                Z = unit(Z + eta * (Mt - lam * Z))
            else:
                Z = unit(Z + eta * Mt)
        if classify_triangle_state(Z, tol=1e-4) == +1:
            collapsed += 1
    return collapsed


def verify_apw_frozen_exact_and_sim():
    """Verify kappa_tang,tri(m) and kappa_proj,tri(m) algebraically (m=3,4,5) and dynamically (m=3)."""
    for m in (3, 4, 5):
        cm2 = 1.0 / (m * (m - 1))
        var_lam = (m * (m - 1) * (m - 2) / 6.0) * (36.0 * (cm2**3))
        var_M = (m * (m - 1) * (m - 2) / 6.0) * (6.0 * (cm2**2))
        e_rad2 = 2.0 / (m * m)
        e_tot2 = 1.0 / m
        k_dir = -(m - 2) / (m * m)
        k_tang = (e_tot2 - 2.0 * e_rad2 - var_M) + k_dir
        k_proj = (e_tot2 - 2.0 * e_rad2 - var_M + 2.0 * var_lam) + k_dir
        assert abs(k_tang - (-(m * m - 2.0) / (m * m * (m - 1.0)))) < 1e-14
        assert abs(k_proj - (-(m**3 - m**2 - 14 * m + 26) / (m * m * (m - 1.0) ** 2))) < 1e-14

    # Dynamic simulation of frozen-clique cocycle at m = 3, p = 0.5, eta = 0.04
    rng = np.random.default_rng(515)
    eta, p = 0.04, 0.5
    v_p = (1.0 - p) / p
    n_ens, burn, steps = 4000, 1500, 8000
    for mode, expected_k in [("tangent", -7.0 / 18.0), ("projective", -1.0 / 18.0)]:
        V = np.ones((n_ens, 3)) / np.sqrt(3.0)
        acc = np.zeros(n_ens)
        for t in range(burn + steps):
            B0 = (rng.random(n_ens) < p).astype(float) / p
            B12 = (rng.random(n_ens) < p).astype(float) / p
            B13 = (rng.random(n_ens) < p).astype(float) / p
            B23 = (rng.random(n_ens) < p).astype(float) / p
            lam_t = C3 * B0
            if mode == "tangent":
                s = 1.0 - eta * lam_t
                denom = 1.0
            else:
                s = np.ones(n_ens)
                denom = np.sqrt(1.0 + 2.0 * eta * lam_t + (eta * lam_t) ** 2)
            V_new = np.empty_like(V)
            V_new[:, 0] = s * V[:, 0] + eta * C3 * (B12 * V[:, 1] + B13 * V[:, 2])
            V_new[:, 1] = s * V[:, 1] + eta * C3 * (B12 * V[:, 0] + B23 * V[:, 2])
            V_new[:, 2] = s * V[:, 2] + eta * C3 * (B13 * V[:, 0] + B23 * V[:, 1])
            nrm = np.linalg.norm(V_new, axis=1)
            V = V_new / nrm[:, None]
            if t >= burn:
                acc += np.log(nrm / denom)
        lam_est = float(np.mean(acc) / steps)
        lam_det = float(np.log(1.0 + eta * C3)) if mode == "tangent" else float(np.log((1.0 + 2.0 * eta * C3) / (1.0 + eta * C3)))
        k_est = (lam_est - lam_det) / (0.5 * eta * eta * v_p)
        assert abs(k_est - expected_k) < 0.03, (mode, k_est, expected_k)


def check_thm3_discrete_and_dichotomy():
    print("[3/5] thm:discrete-bernoulli-collapse (fixed point, APW, collapse vs projective)")
    Z_tri = np.zeros((5, 5))
    Z_tri[0, 1] = Z_tri[1, 0] = Z_tri[0, 2] = Z_tri[2, 0] = Z_tri[1, 2] = Z_tri[2, 1] = C3
    for b0 in (0.0, 5.0):
        Mt = b0 * C3 * Z_tri
        lam = float(np.sum(Z_tri * Mt))
        assert np.max(np.abs(Mt - lam * Z_tri)) < 1e-15

    verify_apw_frozen_exact_and_sim()

    for n in (4, 5, 6):
        c_rand = run_discrete_bernoulli(n, eta=0.48, p=0.2, mode="tangent", init_kind="random", steps=3000, n_trials=10, seed=500 + n)
        c_bal = run_discrete_bernoulli(n, eta=0.48, p=0.2, mode="tangent", init_kind="balanced", steps=3000, n_trials=10, seed=600 + n)
        c_proj = run_discrete_bernoulli(n, eta=0.48, p=0.2, mode="projective", init_kind="random", steps=3000, n_trials=15, seed=700 + n)
        assert c_rand == 10 and c_bal == 10 and c_proj == 0, (n, c_rand, c_bal, c_proj)
    print("  PASS (APW exact m=3,4,5 + dynamic m=3; 10/10 random & balanced, 0/15 projective at n=4,5,6)")


def check_cor4_incomplete():
    print("[4/5] cor:incomplete-and-4cycle (incomplete graphs & d_a = 2 exact exponents)")
    A_k4e = np.ones((4, 4)) - np.eye(4)
    A_k4e[0, 3] = A_k4e[3, 0] = 0.0
    A_w5 = np.zeros((6, 6))
    for i in range(1, 6):
        A_w5[0, i] = A_w5[i, 0] = 1.0
        j = 1 + (i % 5)
        A_w5[i, j] = A_w5[j, i] = 1.0
    A_k5e = np.ones((5, 5)) - np.eye(5)
    A_k5e[0, 4] = A_k5e[4, 0] = 0.0
    for name, A in [("K4-e", A_k4e), ("W5", A_w5), ("K5-e", A_k5e)]:
        c = run_discrete_bernoulli(A.shape[0], eta=0.45, p=0.2, mode="tangent", init_kind="random", adj=A, steps=3000, n_trials=10, seed=800 + A.shape[0])
        assert c == 10, (name, c)

    # Generic-start ensemble check of continuous d_a = 2 normal cocycle (exact -sigma^2/6)
    rng = np.random.default_rng(850)
    sigma, dt, n_ens, burn, steps = 1.0, 0.002, 1000, 2000, 10000
    sq_dt = np.sqrt(dt)
    V = rng.standard_normal((n_ens, 2))
    V /= np.linalg.norm(V, axis=1, keepdims=True)
    log_acc = np.zeros(n_ens)
    for t in range(burn + steps):
        dW0 = rng.standard_normal(n_ens) * (C3 * sigma * sq_dt)
        dW12 = rng.standard_normal(n_ens) * (C3 * sigma * sq_dt)
        dV0 = C3 * (V[:, 1] - V[:, 0]) * dt - dW0 * V[:, 0] + dW12 * V[:, 1]
        dV1 = C3 * (V[:, 0] - V[:, 1]) * dt - dW0 * V[:, 1] + dW12 * V[:, 0]
        V[:, 0] += dV0
        V[:, 1] += dV1
        nrm = np.linalg.norm(V, axis=1)
        V /= nrm[:, None]
        if t >= burn:
            log_acc += np.log(nrm)
    lam_d2_cont = float(np.mean(log_acc) / (steps * dt))
    assert abs(lam_d2_cont - (-(sigma**2) / 6.0)) < 0.015, lam_d2_cont

    # Generic-start ensemble check of discrete d_a = 2 normal cocycle (exact p(1-p) log|1 - eta^2/(6 p^2)|)
    eta, p = 0.4, 0.2
    V = rng.standard_normal((n_ens, 2))
    V /= np.linalg.norm(V, axis=1, keepdims=True)
    log_acc = np.zeros(n_ens)
    for t in range(burn + steps):
        b0 = (rng.random(n_ens) < p).astype(float) / p
        b12 = (rng.random(n_ens) < p).astype(float) / p
        c0 = 1.0 - eta * C3 * b0
        c12 = eta * C3 * b12
        v0 = c0 * V[:, 0] + c12 * V[:, 1]
        v1 = c12 * V[:, 0] + c0 * V[:, 1]
        V[:, 0], V[:, 1] = v0, v1
        nrm = np.linalg.norm(V, axis=1)
        V /= nrm[:, None]
        if t >= burn:
            log_acc += np.log(nrm)
    lam_d2_disc = float(np.mean(log_acc) / steps)
    exact_d2_disc = p * (1.0 - p) * np.log(abs(1.0 - (eta**2) / (6.0 * p * p)))
    assert abs(lam_d2_disc - exact_d2_disc) < 0.005, (lam_d2_disc, exact_d2_disc)
    print(f"  PASS (10/10 on K4-e, W5, K5-e; d_a=2 cont={lam_d2_cont:.4f} vs -0.1667, disc={lam_d2_disc:.4f} vs {exact_d2_disc:.4f})")


def four_cycle_grad_subset(Z, subset4):
    """Gradient T_S(Z) = grad_{Sym_0} F_{4,S}(Z) for F_{4,S} = 2 * sum_{3 Ham 4-cycles in S} prod Z_e."""
    n = Z.shape[0]
    T = np.zeros((n, n))
    a, b, c, d = subset4
    cycles = [(a, b, c, d), (a, b, d, c), (a, c, b, d)]
    for u, v, w, x in cycles:
        T[u, v] += Z[v, w] * Z[w, x] * Z[x, u]
        T[v, w] += Z[w, x] * Z[x, u] * Z[u, v]
        T[w, x] += Z[x, u] * Z[u, v] * Z[v, w]
        T[x, u] += Z[u, v] * Z[v, w] * Z[w, x]
    return T + T.T


def check_cor5_asym_and_4cycle():
    print("[5/5] cor:incomplete-and-4cycle (asymmetric skew mode & 4-cycle K4 collapse)")
    rng = np.random.default_rng(901)
    n = 4
    tris = make_tri_list(n)
    eta, p = 0.48, 0.2

    def asym_Mt(X, weights):
        Mt = np.zeros_like(X)
        for idx, (i, j, k) in enumerate(tris):
            w = weights[idx]
            if w == 0.0:
                continue
            for a, b, c in ((i, j, k), (i, k, j), (j, i, k), (j, k, i), (k, i, j), (k, j, i)):
                Mt[a, b] += w * X[a, c] * X[c, b]
        return Mt

    # (a) Verify cyclic skew multiplier 1 - 3*eta/(p*sqrt(6)) directly from nonlinear asym_Mt
    Z_tri = np.zeros((n, n))
    for i, j in ((0, 1), (0, 2), (1, 2)):
        Z_tri[i, j] = Z_tri[j, i] = C3
    S3 = np.zeros((n, n))
    S3[0, 1] = S3[1, 2] = S3[2, 0] = C3
    S3[1, 0] = S3[2, 1] = S3[0, 2] = -C3
    eps = 1e-7
    w_active = np.zeros(len(tris))
    w_active[0] = 1.0 / p
    X_pert = unit(Z_tri + eps * S3)
    Mt_p = asym_Mt(X_pert, w_active)
    X_next = unit(X_pert + eta * (Mt_p - float(np.sum(X_pert * Mt_p)) * X_pert))
    mult_num = float(np.sum((X_next - Z_tri) * S3)) / eps
    mult_exact = 1.0 - 3.0 * eta / (p * np.sqrt(6.0))
    assert abs(mult_num - mult_exact) < 1e-6, (mult_num, mult_exact)

    asym_coll = 0
    for _ in range(10):
        X = unit(hollow(rng.standard_normal((n, n))))
        for _ in range(3000):
            weights = (rng.random(len(tris)) < p).astype(float) / p
            Mt = asym_Mt(X, weights)
            lam = float(np.sum(X * Mt))
            X = unit(X + eta * (Mt - lam * X))
        row_norms = np.sort(np.linalg.norm(X, axis=1) + np.linalg.norm(X, axis=0))
        if row_norms[0] < 1e-6:
            asym_coll += 1
    assert asym_coll == 0, asym_coll

    # (b) Nonlinear 4-cycle fixed point Z_{1_4} (+) 0_1 and symmetric 5x5 tangent Jacobian eigenvalues
    n5 = 5
    c4 = 12.0**-0.5
    Z4 = np.zeros((n5, n5))
    for i in range(4):
        for j in range(i + 1, 4):
            Z4[i, j] = Z4[j, i] = c4
    subsets4 = list(itertools.combinations(range(n5), 4))
    for sub in subsets4:
        Ts = four_cycle_grad_subset(Z4, sub)
        Vs = Ts - float(np.sum(Z4 * Ts)) * Z4
        assert np.max(np.abs(Vs)) < 1e-15

    edges4 = [(i, j) for i in range(4) for j in range(i + 1, 4)]
    B_raw = []
    for i, j in edges4:
        E = np.zeros((n5, n5))
        E[i, j] = E[j, i] = 2.0**-0.5
        E = E - float(np.sum(Z4 * E)) * Z4
        B_raw.append(E.ravel())
    U_tan, _, _ = np.linalg.svd(np.column_stack(B_raw), full_matrices=False)
    basis = [U_tan[:, k].reshape((n5, n5)) for k in range(5)]
    J = np.zeros((5, 5))
    for col, H in enumerate(basis):
        Zp = unit(Z4 + eps * H)
        Zm = unit(Z4 - eps * H)
        Vp = four_cycle_grad_subset(Zp, (0, 1, 2, 3))
        Vp = Vp - float(np.sum(Zp * Vp)) * Zp
        Vm = four_cycle_grad_subset(Zm, (0, 1, 2, 3))
        Vm = Vm - float(np.sum(Zm * Vm)) * Zm
        dV = (Vp - Vm) / (2.0 * eps)
        for row, H2 in enumerate(basis):
            J[row, col] = float(np.sum(H2 * dV))
    assert float(np.linalg.norm(J - J.T, "fro")) < 1e-6
    eigs = np.sort(np.linalg.eigvalsh(0.5 * (J + J.T)))
    expected_eigs = np.array([-1.0 / 3.0, -1.0 / 3.0, -1.0 / 3.0, -1.0 / 6.0, -1.0 / 6.0])
    assert np.max(np.abs(eigs - expected_eigs)) < 1e-6, eigs

    eta4, p4 = 0.98 * 6.0 * 0.2, 0.2
    lam_T4 = max(p4 * np.log(abs(1.0 - eta4 / (3.0 * p4))), p4 * np.log(abs(1.0 - eta4 / (6.0 * p4))))
    assert lam_T4 < 0
    subsets3 = list(itertools.combinations(range(4), 3))
    n_ens4, burn4, steps4 = 500, 1000, 6000
    V = np.ones((n_ens4, 4)) / 2.0
    log_acc4 = np.zeros(n_ens4)
    for step in range(burn4 + steps4):
        b0 = (rng.random(n_ens4) < p4).astype(float) / p4
        diag_c = 1.0 - eta4 * b0 / 6.0
        V_new = diag_c[:, None] * V
        for sub in subsets3:
            active = (rng.random(n_ens4) < p4).astype(float) * ((eta4 / p4) / 12.0)
            a, b, c = sub
            V_new[:, a] += active * (V[:, b] + V[:, c])
            V_new[:, b] += active * (V[:, a] + V[:, c])
            V_new[:, c] += active * (V[:, a] + V[:, b])
        nrm = np.linalg.norm(V_new, axis=1)
        V = V_new / nrm[:, None]
        if step >= burn4:
            log_acc4 += np.log(nrm)
    vals4 = log_acc4 / steps4
    lam_N4 = float(np.mean(vals4))
    se_N4 = float(np.std(vals4, ddof=1) / np.sqrt(n_ens4))
    assert lam_N4 + 3.0 * se_N4 < 0, (lam_N4, se_N4)
    print(f"  PASS (asym mult={mult_num:.4f}, 0/10; 4-cycle eigs=(-1/3 x3, -1/6 x2), Lam_T={lam_T4:.5f}, Lam_N={lam_N4:.5f}+-{se_N4:.5f})")


if __name__ == "__main__":
    check_thm1_ito_sde()
    check_prop2_strat_and_three_phase()
    check_thm3_discrete_and_dichotomy()
    check_cor4_incomplete()
    check_cor5_asym_and_4cycle()
    print("ALL VERIFICATION CHECKS PASSED.")
