"""
Worked example on a fixed test projector (data/A.csv, data/Q.csv, data/P.csv) for
"Sharp residual certificates for approximate orthogonal projectors: density-matrix purification and lazy re-projection" (Kubwimana, Reddy, Mkenyeleye).

A is a 100 x 10 Gaussian matrix, Q the orthonormal factor of its QR factorisation and P = Q Q^T the
rank-10 orthogonal projector onto its column space (n = 100, p = 10, as in Tables 1 and 2).
The script
  1. checks the stored data and evaluates the floating-point certificate of Proposition 4.8 on P,
  2. tests Theorem 4.2 for five perturbation types of P (30 seeds each),
  3. checks the equality cases of Proposition 4.5 (rank-one and equal-singular-value tangent perturbations),
  4. checks the Gaussian scaling remark after Proposition 4.5: rho/eps^2 ~ ((n+1)/(2p(n-p)))^(1/2).
Because all quantities are unitarily invariant, any rank-10 projector of order 100 gives the same
statistics; the file is a fixed, shareable instance, not an additional experiment.

Usage:  python check_dataset.py      -> results/dataset.json, results/dataset_certificate_checks.csv
"""
import json, os, sys, csv
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import exps as X

OUT = os.path.join(HERE, "results"); os.makedirs(OUT, exist_ok=True)
load = lambda name: np.loadtxt(os.path.join(HERE, "data", name), delimiter=",")
A, Q, P = load("A.csv"), load("Q.csv"), load("P.csv")
n, p = Q.shape; u = X.U64
out = {}

# 1. stored data and floating-point certificate (Proposition 4.8)
rho = X.residual(P); d, _ = X.dist_to_projectors(P)
rh = np.linalg.norm(P @ P - P); ah = np.sum(P * P)
rho_plus = (rh / (1 - X.gamma(n * n + 1)) + (1 + u) * X.gamma(n) * ah / (1 - X.gamma(n * n))) / (1 - u)
out["stored"] = dict(QR_of_A=float(np.linalg.norm(np.abs(np.linalg.qr(A)[0]) - np.abs(Q))),
                     orthonormality_drift=float(np.linalg.norm(Q.T @ Q - np.eye(p))),
                     P_minus_QQt=float(np.linalg.norm(P - Q @ Q.T)), trace=float(np.trace(P)),
                     rho=float(rho), delta_exact=float(d), rho_plus=float(rho_plus),
                     certified_bound_phi_rho_plus=float(X.phi(rho_plus)), eta_fl=float(X.fp_floor(P)))

# 2. Theorem 4.2 for five perturbation types
rows = []
for kind in ["tangent", "outward", "normal", "mixed", "inward"]:
    for eps in [1e-1, 1e-2, 1e-3]:
        rr = []
        for s in range(30):
            rng = np.random.default_rng(1000 * s + 7)
            E, _, _ = X.perturbation(rng, Q, kind, eps); Ap = P + E
            r = X.residual(Ap); dd, _ = X.dist_to_projectors(Ap); fl = X.fp_floor(Ap)
            ok = X.psi(max(r - fl, 0)) - 1e-15 <= dd <= X.phi(r + fl) + 1e-15
            rr.append((dd / X.psi(r), dd / X.phi(r), dd / (2 * r), ok))
        a = np.array(rr, float)
        rows.append([kind, eps, 30, bool(a[:, 3].all()), a[:, 0].mean(), a[:, 1].mean(), a[:, 2].mean()])
with open(os.path.join(OUT, "dataset_certificate_checks.csv"), "w", newline="") as f:
    w = csv.writer(f); w.writerow(["kind", "eps", "trials", "all_valid", "d_over_psi", "d_over_phi", "d_over_2rho"]); w.writerows(rows)

# 3. equality cases of Proposition 4.5
rng = np.random.default_rng(1); U = X.adapted_basis(rng, Q); eps = 1e-2
def tangent(D):
    B = np.zeros((n, n)); B[:p, p:] = D; B[p:, :p] = D.T; B *= eps / np.linalg.norm(B); return P + U @ B @ U.T
D1 = np.zeros((p, n - p)); D1[0, 0] = 1
De = np.zeros((p, n - p)); De[np.arange(p), np.arange(p)] = 1
Ae = tangent(De); re = X.residual(Ae); de, _ = X.dist_to_projectors(Ae)
out["prop45"] = dict(rank_one_rho_over_eps2=float(X.residual(tangent(D1)) / eps ** 2), predicted_rank_one=float(1 / np.sqrt(2)),
                     equal_sv_rho_over_eps2=float(re / eps ** 2), predicted_equal_sv=float(1 / np.sqrt(2 * p)),
                     delta=float(de), sqrt2_psi_rho_over_sqrt2=float(np.sqrt(2) * X.psi(re / np.sqrt(2))), psi_rho=float(X.psi(re)))

# 4. Gaussian scaling remark
g = []
for s in range(2000):
    rng = np.random.default_rng(50000 + s); E, _, _ = X.perturbation(rng, Q, "tangent", 1e-3); g.append(X.residual(P + E) / 1e-6)
g = np.array(g)
out["gaussian_scaling"] = dict(predicted=float(np.sqrt((n + 1) / (2 * p * (n - p)))), mean=float(g.mean()), sd=float(g.std(ddof=1)), draws=len(g))

json.dump(out, open(os.path.join(OUT, "dataset.json"), "w"), indent=1)
print(json.dumps(out, indent=1))
for r in rows:
    print("%-8s eps %.0e valid %s  d/psi %.4f  d/phi %.4f  d/2rho %.3f" % (r[0], r[1], r[3], r[4], r[5], r[6]))
