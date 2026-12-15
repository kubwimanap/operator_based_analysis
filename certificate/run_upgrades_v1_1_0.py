"""
Reproduction script for the v1.1.0 Afrika Matematika manuscript upgrades:
  1. Section 4.5 / Theorem 4.13 & Section 6.2: Non-symmetric approximate projectors
     and exact unification with the Tian-Xu-Fu [34] / Andruchow [5] matched projection.
  2. Section 6.4: Self-consistent nonlinear Fock projector objective (coupled
     Hartree-Fock operator F(P) with matrix-free trace-Rayleigh midpoint shift)
     comparing certified lazy re-projection with uncertified re-projection policies
     across 30 deterministic SplitMix64 seeds.
  3. Section 5.2 / Corollary 5.7 & Section 6.5: Threshold-truncated canonical
     density-matrix purification (n = 400 disordered dimerised chain at half filling).

Uses an explicit SplitMix64 + Box-Muller generator for cross-platform bit-reproducible
test matrices across Python/NumPy and C#/.NET IEEE binary64 environments.
"""

from __future__ import annotations
import math
import numpy as np


class SplitMix64:
    """Cross-language deterministic 64-bit PRNG."""

    def __init__(self, seed: int) -> None:
        self.state = seed & 0xFFFFFFFFFFFFFFFF

    def next_uint64(self) -> int:
        self.state = (self.state + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
        z = self.state
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
        return (z ^ (z >> 31)) & 0xFFFFFFFFFFFFFFFF

    def next_uniform(self) -> float:
        return (self.next_uint64() >> 11) * (1.0 / (1 << 53))

    def next_normal(self) -> float:
        u1 = max(1e-15, self.next_uniform())
        u2 = self.next_uniform()
        return math.sqrt(-2.0 * math.log(u1)) * math.cos(2.0 * math.pi * u2)


def phi(r: float) -> float:
    return 2.0 * r / (1.0 + math.sqrt(max(0.0, 1.0 - 4.0 * r)))


def psi(r: float) -> float:
    return 2.0 * r / (1.0 + math.sqrt(1.0 + 4.0 * r))


def sym(A: np.ndarray) -> np.ndarray:
    return 0.5 * (A + A.T)


def skew(A: np.ndarray) -> np.ndarray:
    return 0.5 * (A - A.T)


def random_orth(n: int, rng: SplitMix64) -> np.ndarray:
    G = np.array([[rng.next_normal() for _ in range(n)] for _ in range(n)], dtype=np.float64)
    for j in range(n):
        for k in range(j):
            G[:, j] -= np.dot(G[:, k], G[:, j]) * G[:, k]
        G[:, j] /= np.linalg.norm(G[:, j])
    return G


def pi_p(A: np.ndarray, p: int) -> tuple[np.ndarray, float, float, int]:
    w, V = np.linalg.eigh(sym(A))
    idx = np.argsort(w)[::-1]
    w, V = w[idx], V[:, idx]
    rk = int(np.sum(w > 0.5))
    di = np.minimum(np.abs(w), np.abs(w - 1.0))
    dpi = np.concatenate([w[:p] - 1.0, w[p:]])
    Vp = V[:, :p]
    return sym(Vp @ Vp.T), float(np.linalg.norm(di)), float(np.linalg.norm(dpi)), rk


def exact_delta_p(A: np.ndarray, p: int) -> float:
    w = np.linalg.eigvalsh(sym(A))[::-1]
    dpi = np.concatenate([w[:p] - 1.0, w[p:]])
    return float(np.linalg.norm(dpi))


def rounding_proj(A: np.ndarray) -> tuple[np.ndarray, int]:
    w, V = np.linalg.eigh(sym(A))
    mask = w > 0.5
    rk = int(np.sum(mask))
    Vr = V[:, mask]
    return sym(Vr @ Vr.T), rk


def run_experiment_1() -> None:
    print("=== Experiment 1A: Exact Oblique Idempotents vs Matched Projection (n=100, p=10, 30 seeds) ===")
    n, p = 100, 10
    max_mid_diff = 0.0
    max_rel_diff = 0.0
    max_norm_B = 0.0
    for seed in range(30):
        rng = SplitMix64(1000 + seed)
        U = random_orth(n, rng)
        B_can = np.zeros((n, n))
        M_can = np.zeros((n, n))
        for j in range(p):
            th = 0.15 + 1.20 * rng.next_uniform()
            B_can[j, j] = 1.0
            B_can[j, p + j] = math.tan(th)
            c, s = math.cos(0.5 * th), math.sin(0.5 * th)
            M_can[j, j] = c * c
            M_can[j, p + j] = M_can[p + j, j] = c * s
            M_can[p + j, p + j] = s * s
            max_norm_B = max(max_norm_B, 1.0 / math.cos(th))
        B = U @ B_can @ U.T
        M_exact = U @ M_can @ U.T
        A, S = sym(B), skew(B)
        PA, _ = rounding_proj(A)
        max_mid_diff = max(max_mid_diff, float(np.linalg.norm(PA - M_exact, "fro")))
        true_dist = float(np.linalg.norm(B - PA, "fro"))
        sw = np.linalg.eigvalsh(S.T @ S)
        psi_sum = sum(psi(float(v)) ** 2 for v in sw if v > 1e-28)
        form_dist = math.sqrt(float(np.linalg.norm(S, "fro")) ** 2 + psi_sum)
        max_rel_diff = max(max_rel_diff, abs(true_dist - form_dist) / true_dist)
    print(f"Max ||B||_2: {max_norm_B:.2f}, Max ||P_sym(B) - m(B)||_F: {max_mid_diff:.2e}, Max formula rel diff: {max_rel_diff:.2e}")

    print("=== Experiment 1B: 900 General Non-Symmetric Approximate Projectors (n=100, p=10) ===")
    eps_list = [1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1]
    total, cert, viol = 0, 0, 0
    max_rel_w_1e2 = 0.0
    ub_ratios_1e1: list[float] = []
    for seed in range(30):
        rng = SplitMix64(2000 + seed)
        U = random_orth(n, rng)
        P0 = U[:, :p] @ U[:, :p].T
        for eps in eps_list:
            for mode in range(5):
                E = np.array([[rng.next_normal() for _ in range(n)] for _ in range(n)])
                Es, Ek = sym(E), skew(E)
                ws = [0.2, 0.7071, 0.95, 0.5, 0.6][mode]
                wk = math.sqrt(1.0 - ws * ws)
                B = P0 + eps * (ws * Es / np.linalg.norm(Es, "fro") + wk * Ek / np.linalg.norm(Ek, "fro"))
                total += 1
                A, S = sym(B), skew(B)
                sig_f = float(np.linalg.norm(S, "fro"))
                rho_sym = float(np.linalg.norm(sym(B @ B - B), "fro"))
                shift = sig_f * sig_f / math.sqrt(2.0)
                rho_m = max(0.0, rho_sym - shift)
                rho_p = rho_sym + shift
                if rho_p < 0.25:
                    cert += 1
                    PA, _ = rounding_proj(A)
                    d_true = float(np.linalg.norm(B - PA, "fro"))
                    lb = math.sqrt(psi(rho_m) ** 2 + sig_f ** 2)
                    ub = math.sqrt(phi(rho_p) ** 2 + sig_f ** 2)
                    if d_true < lb - 1e-13 or d_true > ub + 1e-13:
                        viol += 1
                    if abs(eps - 1e-2) < 1e-12:
                        max_rel_w_1e2 = max(max_rel_w_1e2, (ub - lb) / d_true)
                    if abs(eps - 1e-1) < 1e-12:
                        ub_ratios_1e1.append(ub / d_true)
    mean_ub_1e1 = sum(ub_ratios_1e1) / len(ub_ratios_1e1)
    print(f"Total: {total}, Certified: {cert}, Violations: {viol}, "
          f"Max rel width (eps=1e-2): {max_rel_w_1e2:.2e}, Mean UB/dist (eps=1e-1): {mean_ub_1e1:.4f}")


def run_experiment_2() -> None:
    print("\n=== Experiment 2: Self-Consistent Nonlinear Fock Objective (n=64, p=10, 30 seeds, trace-Rayleigh shift) ===")
    beta = 0.8
    n, p = 64, 10
    eta = 0.30
    u = 2.0 ** -53
    gamma = lambda m: (m * u) / (1.0 - m * u)
    tau = 1e-10
    idx = np.arange(n)
    Vcoul = 1.0 / (1.0 + np.abs(idx[:, None] - idx[None, :]))
    pol_names = [
        "Always re-project (no shift)",
        "Always re-project (+ shift)",
        "Certified + shift",
        "A priori + shift",
        "Every 10th (+ shift)",
        "Every 10th (no shift)",
        "Purify every step (+ shift)",
    ]
    stats = {name: [0, 0.0, 0.0, 0.0, 0.0, 0.0] for name in pol_names}

    for seed in range(30):
        rng = SplitMix64(5000 + seed)
        U0 = random_orth(n, rng)
        eig0 = np.array([2.0 + 0.5 * (p - 1 - i) / (p - 1) for i in range(p)] +
                        [1.5 * rng.next_uniform() for _ in range(n - p)], dtype=np.float64)
        A0 = sym((U0 * eig0) @ U0.T)
        Uinit = random_orth(n, rng)
        Pinit = sym(Uinit[:, :p] @ Uinit[:, :p].T)

        def build_F(Pcur: np.ndarray) -> np.ndarray:
            F = A0 + 0.5 * beta * (Vcoul * Pcur)
            F[np.diag_indices(n)] += 2.0 - beta * (Vcoul @ np.diag(Pcur))
            return F

        Pref = Pinit.copy()
        for _ in range(400):
            F = build_F(Pref)
            FP = F @ Pref
            G = FP.T - Pref @ FP
            Sstep = G + G.T
            if np.linalg.norm(Sstep, "fro") < 1e-13:
                break
            Pref, _, _, _ = pi_p(Pref + eta * Sstep, p)

        for pol, name in enumerate(pol_names):
            Pk = Pinit.copy()
            use_shift = pol not in (0, 5)
            acc_ap = 0.0
            eigs, work, max_dp, conv = 0, 0.0, 0.0, False
            iters = 0
            for k in range(400):
                iters = k + 1
                Fcur = build_F(Pk)
                PF = Pk @ Fcur
                mu = 0.0
                if use_shift:
                    tr_f = float(np.trace(Fcur))
                    tr_pf = float(np.trace(PF))
                    mu = 0.5 * (tr_pf / p + (tr_f - tr_pf) / (n - p))
                PB = PF - mu * Pk
                PBP = PB @ Pk
                work += 2.0
                G = PB - PBP
                Ek = eta * (G + G.T)
                ek_nrm = float(np.linalg.norm(Ek, "fro"))
                if ek_nrm / eta < 1e-10:
                    conv = True
                    break
                if math.isnan(ek_nrm) or ek_nrm > 1e5:
                    break
                Pnext = sym(Pk + Ek)
                if pol in (0, 1):
                    Pk, _, _, _ = pi_p(Pnext, p)
                    eigs += 1
                    work += 4.5
                elif pol == 2:
                    P2 = Pnext @ Pnext
                    work += 1.0
                    r_hat = float(np.linalg.norm(P2 - Pnext, "fro"))
                    a_hat = float(np.sum(Pnext * Pnext))
                    rho_p = (r_hat / (1.0 - gamma(n * n + 1)) + gamma(n + 1) * a_hat / (1.0 - gamma(n * n))) / (1.0 - u)
                    pk_nrm = float(np.linalg.norm(Pk, "fro"))
                    if (rho_p > (1.0 - gamma(20)) * tau * (1.0 - tau) or
                            (1.0 + gamma(n * n + 1)) * ek_nrm + 3.0 * u * (pk_nrm + ek_nrm) >= (1.0 - gamma(20)) * (0.5 - tau)):
                        Pk, _, _, _ = pi_p(Pnext, p)
                        eigs += 1
                        work += 4.5
                    else:
                        Pk = Pnext
                elif pol == 3:
                    acc_ap += (ek_nrm ** 2) / math.sqrt(2.0)
                    if acc_ap > tau:
                        Pk, _, _, _ = pi_p(Pnext, p)
                        eigs += 1
                        work += 4.5
                        acc_ap = 0.0
                    else:
                        Pk = Pnext
                elif pol in (4, 5):
                    if (k + 1) % 10 == 0:
                        Pk, _, _, _ = pi_p(Pnext, p)
                        eigs += 1
                        work += 4.5
                    else:
                        Pk = Pnext
                elif pol == 6:
                    P2 = Pnext @ Pnext
                    P3 = P2 @ Pnext
                    work += 2.0
                    Pk = sym(3.0 * P2 - 2.0 * P3)

                if not math.isnan(float(Pk[0, 0])) and float(np.linalg.norm(Pk, "fro")) <= 1e5:
                    max_dp = max(max_dp, exact_delta_p(Pk, p))
                else:
                    max_dp = float("inf")
                    conv = False
                    break

            if math.isnan(float(Pk[0, 0])) or float(np.linalg.norm(Pk, "fro")) > 1e5:
                Qfin = Pinit
            else:
                Qfin, _, _, _ = pi_p(Pk, p)
            sub_err = float(np.linalg.norm(Qfin - Pref, "fro")) / math.sqrt(2.0)
            st = stats[name]
            st[0] += int(conv)
            st[1] += iters
            st[2] += eigs
            st[3] += work
            st[4] = max(st[4], max_dp)
            st[5] = max(st[5], sub_err)

    for name in pol_names:
        st = stats[name]
        print(f"  {name:28s} | Conv {st[0]:2d}/30 | Iter {st[1]/30:5.1f} | Eig {st[2]/30:5.1f} "
              f"| Work {st[3]/30:5.0f} | Max dp {st[4]:9.2e} | Max SubErr {st[5]:8.2e}")


def run_experiment_3() -> None:
    print("\n=== Experiment 3: Threshold-Truncated Canonical Purification (Chain n=400, ne=200) ===")
    n, ne = 400, 200
    u = 2.0 ** -53
    gamma = lambda m: (m * u) / (1.0 - m * u)
    rng = SplitMix64(9001)
    H = np.zeros((n, n))
    for i in range(n):
        H[i, i] = 0.2 * (2.0 * rng.next_uniform() - 1.0)
        if i < n - 1:
            hop = (-1.25 if i % 2 == 0 else -0.75) + 0.05 * (2.0 * rng.next_uniform() - 1.0)
            H[i, i + 1] = H[i + 1, i] = hop
    hw, hV = np.linalg.eigh(H)
    gap = float(hw[ne] - hw[ne - 1])
    Pstar = sym(hV[:, :ne] @ hV[:, :ne].T)

    rad = np.sum(np.abs(H), axis=1) - np.abs(np.diag(H))
    h_min = float(np.min(np.diag(H) - rad))
    h_max = float(np.max(np.diag(H) + rad))
    mu_bar = float(np.trace(H)) / n
    alpha = min(ne / (h_max - mu_bar), (n - ne) / (mu_bar - h_min)) / n
    X0 = (ne / n) * np.eye(n) - alpha * (H - mu_bar * np.eye(n))

    for thresh in (0.0, 1e-6, 1e-5, 1e-4):
        X = X0.copy()
        b_from, r_from, cert_b = -1, -1, 0.0
        nnz_frac, tr_diff, total_it = 1.0, 0.0, 0
        for it in range(1, 12):
            total_it = it
            X2 = X @ X
            X3 = X2 @ X
            c = float(np.trace(X2 - X3) / np.trace(X - X2))
            if c >= 0.5:
                Xn = ((1.0 + c) * X2 - X3) / c
            else:
                Xn = ((1.0 - 2.0 * c) * X + (1.0 + c) * X2 - X3) / (1.0 - c)
            Xn = sym(Xn)
            if thresh > 0.0:
                Xn[np.abs(Xn) < thresh] = 0.0
            X = Xn
            nnz_frac = float(np.count_nonzero(X)) / (n * n)
            Xsq = X @ X
            r_hat = float(np.linalg.norm(Xsq - X, "fro"))
            a_hat = float(np.sum(X * X))
            rho_p = (r_hat / (1.0 - gamma(n * n + 1)) + gamma(n + 1) * a_hat / (1.0 - gamma(n * n))) / (1.0 - u)
            tr_x = float(np.trace(X))
            tr_diff = abs(tr_x - ne)
            if rho_p < 0.25:
                if b_from < 0:
                    b_from = it
                cert_b = phi(rho_p)
                if r_from < 0 and (tr_diff + gamma(n) * abs(tr_x) + math.sqrt(n) * cert_b < 0.5):
                    r_from = it
            if it >= 10 and r_hat < max(1e-12, 3.0 * n * thresh):
                break
        PX, rk = rounding_proj(X)
        print(f"  thresh={thresh:.0e} (gap={gap:.3f}): iters={total_it}, boundFrom={b_from}, rankFrom={r_from}, "
              f"nnz={nnz_frac:.1%}, |trX-ne|={tr_diff:.1e}, rank={rk}, ||X-PX||_F={np.linalg.norm(X-PX,'fro'):.2e}, "
              f"phi(rho+)={cert_b:.2e}, ||PX-P*||_F={np.linalg.norm(PX-Pstar,'fro'):.2e}, ||X-P*||_F={np.linalg.norm(X-Pstar,'fro'):.2e}")


if __name__ == "__main__":
    run_experiment_1()
    run_experiment_2()
    run_experiment_3()
