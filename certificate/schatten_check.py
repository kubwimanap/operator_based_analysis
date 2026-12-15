"""
Random tests of Theorem 4.11 and Remark 4.12 (unitarily invariant norms) of
"Sharp residual certificates for approximate orthogonal projectors: density-matrix purification and lazy re-projection" (Kubwimana, Reddy, Mkenyeleye).

Random symmetric matrices of order 2..29 with random rank and random perturbation of a random
subset of eigenvalues (standard deviations 1e-4 to 0.25) are tested in the Schatten norms
p = 1, 1.5, 2, 3, inf. For each (matrix, norm) pair the script checks
  (b) psi(rho_p) <= dist_p(A, Pi) <= phi(rho_p)                 when rho_p < 1/4,
  (a) psi(rho_inf)/rho_inf * rho_p <= dist_p <= phi(rho_inf)/rho_inf * rho_p   when rho_inf < 1/4,
counts the pairs where (a) is strictly sharper than (b) and those where only (a) applies
(rho_p >= 1/4 > rho_inf), and finally checks Lemma 4.10 (the rounding is a nearest projector)
against random projectors of every rank.

Usage:  python schatten_check.py      -> results/schatten.json
"""
import json, os
import numpy as np

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
os.makedirs(OUT, exist_ok=True)

rng = np.random.default_rng(1)
phi = lambda r: 2 * r / (1 + np.sqrt(1 - 4 * r))
psi = lambda r: 2 * r / (1 + np.sqrt(1 + 4 * r))


def sch(x, p):
    x = np.abs(x)
    return np.max(x) if p == np.inf else (x ** p).sum() ** (1 / p)


viol = 0; tested = 0; mixed_better = 0; beyond = 0
for trial in range(20000):
    n = rng.integers(2, 30); k = rng.integers(0, n + 1)
    lam = np.r_[np.ones(k), np.zeros(n - k)] + rng.normal(0, 10 ** rng.uniform(-4, -0.6), n) * (rng.random(n) < rng.uniform(0.1, 1))
    Q, _ = np.linalg.qr(rng.normal(size=(n, n))); A = (Q * lam) @ Q.T; A = (A + A.T) / 2
    ev = np.linalg.eigvalsh(A); d = np.minimum(abs(ev), abs(ev - 1)); r = abs(ev ** 2 - ev)
    rinf = r.max()
    if rinf >= 0.25:
        continue
    for p in [1, 1.5, 2, 3, np.inf]:
        rp = sch(r, p); dp = sch(d, p)
        mixU = phi(rinf) / rinf * rp if rinf > 0 else 0; mixL = psi(rinf) / rinf * rp if rinf > 0 else 0
        if rp < 0.25:
            tested += 1
            if dp > phi(rp) * (1 + 1e-9) + 1e-14 or dp < psi(rp) * (1 - 1e-9) - 1e-14:
                viol += 1
            if mixU < phi(rp) - 1e-15:
                mixed_better += 1
        else:
            beyond += 1
        if dp > mixU * (1 + 1e-9) + 1e-14 or dp < mixL * (1 - 1e-9) - 1e-14:
            viol += 1
print("tested", tested, "violations", viol, "mixed strictly better", mixed_better,
      "cases rho_p>=1/4 but rho_inf<1/4 (only (a) applies)", beyond)
# Lemma 4.10: no random projector is closer than the rounding, in Schatten norms
worse = 0
for t in range(3000):
    n = 6; A = rng.normal(size=(n, n)) * 0.2; A = (A + A.T) / 2 + np.diag(rng.integers(0, 2, n))
    ev, V = np.linalg.eigh(A); P = (V * (ev > 0.5)) @ V.T
    for p in [1, 2, 4]:
        best = sch(np.linalg.eigvalsh(A - P), p)
        for s in range(20):
            k = rng.integers(0, n + 1); U, _ = np.linalg.qr(rng.normal(size=(n, n))); Qp = U[:, :k] @ U[:, :k].T
            if sch(np.linalg.eigvalsh(A - Qp), p) < best - 1e-12:
                worse += 1
print("random projectors beating rounding:", worse)
json.dump(dict(pairs_tested=tested, violations=viol, mixed_strictly_sharper=mixed_better,
               only_mixed_applies=beyond, random_projectors_beating_rounding=worse),
          open(os.path.join(OUT, "schatten.json"), "w"), indent=1)
