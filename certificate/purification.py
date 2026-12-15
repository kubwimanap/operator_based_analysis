"""
Certified canonical purification (Section 6.5, Table 4, Proposition 5.6) of
"Sharp residual certificates for approximate orthogonal projectors: density-matrix purification and lazy re-projection" (Kubwimana, Reddy, Mkenyeleye).

Canonical purification (Palser and Manolopoulos 1998) at half filling for four model Hamiltonians:
a disordered dimerised chain (n = 400, 1000) and a disordered square lattice with a staggered
potential (n = 400, 900). The starting matrix uses Gershgorin bounds for the spectrum of H.
The exact density matrix P* (full diagonalisation) is used only as a reference.

For every iterate X the script records
  tr(X - X^2)            (rank / electron-count test of Proposition 5.6: certified when < 1/4),
  rho = ||X^2 - X||_F     (error certificate: rho <= ||X - P*||_F <= phi(rho) when rho < 1/4),
  ||X - P*||_F            (true error),
and it reports, per problem: the gap of H, the number of iterations, the first iteration at which
the error bound applies, the first iteration at which the electron count is certified, the ratio
phi(rho)/||X - P*||_F there and one iteration later, the number of certificate violations, and the
cost ratio (time of one dense eigendecomposition / time to form X^2 - X and its Frobenius norm).

Usage:  python purification.py        -> results/purification.json, ../results/purification_iterates.csv
"""
import json, os, time, csv
import numpy as np

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
os.makedirs(OUT, exist_ok=True)


def phi(r):
    return 2.0 * r / (1.0 + np.sqrt(1.0 - 4.0 * r))


def hamiltonian(n, kind, rng, W=1.0):
    if kind == "chain":   # 1D tight-binding chain, alternating hoppings 1.0 / 0.6, on-site disorder in [-W/2, W/2]
        H = np.zeros((n, n)); t = np.where(np.arange(n - 1) % 2 == 0, 1.0, 0.6)
        H[np.arange(n - 1), np.arange(1, n)] = -t; H = H + H.T
        H += np.diag(rng.uniform(-W / 2, W / 2, n))
        return H
    if kind == "lattice":  # m x m square lattice, hopping 1, disorder in [-W/2, W/2], staggered potential +-1.5
        m = int(np.sqrt(n)); n = m * m; H = np.zeros((n, n))
        for i in range(m):
            for j in range(m):
                k = i * m + j
                if j + 1 < m:
                    H[k, k + 1] = H[k + 1, k] = -1
                if i + 1 < m:
                    H[k, k + m] = H[k + m, k] = -1
        H += np.diag(rng.uniform(-W / 2, W / 2, n) + 1.5 * ((np.arange(n) % 2) * 2 - 1))
        return H
    raise ValueError(kind)


def gershgorin(H):
    r = np.abs(H).sum(1) - np.abs(np.diag(H))
    return float((np.diag(H) - r).min()), float((np.diag(H) + r).max())


def canonical_purification(H, ne, maxit=200):
    """Yields the iterates X_0, X_1, ... of canonical purification (Palser-Manolopoulos)."""
    n = len(H); emin, emax = gershgorin(H)
    mu = np.trace(H) / n; lam = min(ne / (emax - mu), (n - ne) / (mu - emin))
    X = lam / n * (mu * np.eye(n) - H) + ne / n * np.eye(n)
    yield X
    for _ in range(maxit):
        X2 = X @ X; X3 = X2 @ X; den = np.trace(X - X2)
        if abs(den) < 1e-14:
            return
        c = np.trace(X2 - X3) / den
        X = ((1 + c) * X2 - X3) / c if c >= 0.5 else ((1 - 2 * c) * X + (1 + c) * X2 - X3) / (1 - c)
        X = 0.5 * (X + X.T)
        yield X


def main():
    rng = np.random.default_rng(0)
    problems = [("chain", 400), ("chain", 1000), ("lattice", 400), ("lattice", 900)]
    summary = []; rows = []
    for kind, n in problems:
        H = hamiltonian(n, kind, rng); n = len(H); ne = n // 2
        ev, V = np.linalg.eigh(H); Pstar = V[:, :ne] @ V[:, :ne].T; gap = float(ev[ne] - ev[ne - 1])
        it = []
        for k, X in enumerate(canonical_purification(H, ne)):
            X2 = X @ X; R = X2 - X
            t1 = float(np.trace(X - X2)); rho = float(np.linalg.norm(R)); err = float(np.linalg.norm(X - Pstar))
            lam = np.linalg.eigvalsh(X)
            bound = phi(rho) if rho < 0.25 else float("nan")
            it.append(dict(k=k, trace_X_minus_X2=t1, rho=rho, bound=bound, true_error=err,
                           eig_min=float(lam.min()), eig_max=float(lam.max()), trace=float(np.trace(X))))
            rows.append([kind, n, k, t1, rho, bound, err, float(lam.min()), float(lam.max())])
            Xlast = X
            if rho < 1e-12:
                break
        kb = next(r["k"] for r in it if r["rho"] < 0.25)
        kr = next(r["k"] for r in it if r["trace_X_minus_X2"] < 0.25)
        ratio = lambda k: it[k]["bound"] / it[k]["true_error"]
        viol = [r for r in it if r["rho"] < 0.25 and r["true_error"] > r["bound"]]
        worst_excess = max([r["true_error"] - r["bound"] for r in viol], default=0.0)
        # cost: one dense eigendecomposition versus forming X^2 - X and its Frobenius norm (3 repeats, median)
        X = Xlast  # the converged iterate
        te = np.median([(lambda t0: (np.linalg.eigh(X), time.perf_counter() - t0)[1])(time.perf_counter()) for _ in range(3)])
        tc = np.median([(lambda t0: (np.linalg.norm(X @ X - X), time.perf_counter() - t0)[1])(time.perf_counter()) for _ in range(3)])
        s = dict(problem=f"{kind}, n = {n}", gap=gap, iterations=it[-1]["k"], error_bound_from=kb,
                 count_certified_from=kr, ratio_first=ratio(kb), ratio_next=ratio(kb + 1),
                 violations=len(viol), worst_excess=worst_excess, cost_ratio_eig_over_cert=float(te / tc))
        summary.append(s)
        print("%-16s gap %.3f iters %2d bound from %2d count from %2d ratio %.3f -> %.3f viol %d (max excess %.1e) eig/cert %.1f"
              % (s["problem"], gap, s["iterations"], kb, kr, s["ratio_first"], s["ratio_next"], len(viol), worst_excess, s["cost_ratio_eig_over_cert"]), flush=True)
    json.dump(summary, open(os.path.join(OUT, "purification.json"), "w"), indent=1)
    with open(os.path.join(OUT, "purification_iterates.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model", "n", "iteration", "trace_X_minus_X2", "rho_F", "bound_phi_rho", "true_error_F", "eig_min", "eig_max"])
        w.writerows(rows)


if __name__ == "__main__":
    main()
