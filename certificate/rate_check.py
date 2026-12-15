"""
Numerical check of Lemma 5.5 (contraction of the standard step) of
"Sharp residual certificates for approximate orthogonal projectors: density-matrix purification and lazy re-projection" (Kubwimana, Reddy, Mkenyeleye).

Seven runs of the standard step T(Q) = pi_p(Q + eta*S(Q)) (re-projection at every step) on symmetric
matrices with p dominant eigenvalues equally spaced in [lo, hi] and n - p eigenvalues uniform in [0, 1]
(Syn construction of Section 6.1), for several step sizes eta*s. For each run the script reports
  q_* = max(|1 - eta g|, |1 - eta s|)       (Lemma 5.5),
  the observed linear rate                   (geometric mean of ||T(Q) - P*|| / ||Q - P*|| once the
                                             error is below 1e-4, until it reaches 1e-11),
  the largest single-step ratio              (at most q_* + C_eta ||Q - P*||, Lemma 5.5),
  the number of steps violating the non-asymptotic bound of Lemma 5.5 (must be zero),
  the certified radius r(q) for q = (1 + q_*)/2 and, for eta = 1/s, the lower bound g/(19 s).

Usage:  python rate_check.py      -> results/rate_check.json
"""
import json, os
import numpy as np

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
os.makedirs(OUT, exist_ok=True)

# (n, p, (lo, hi) of the dominant eigenvalues, seed, eta*s)
RUNS = [(100, 10, (1.1, 2.0), 3, 1.0),
        (300, 10, (1.5, 2.0), 11, 1.0),
        (300, 10, (1.5, 2.0), 12, 0.5),
        (200, 5, (1.03, 1.5), 13, 1.0),
        (100, 10, (1.1, 2.0), 14, 1.5),
        (100, 10, (1.1, 2.0), 3, 1.95),
        (100, 10, (1.6, 2.0), 5, 1.95)]


def matrix(n, p, top, seed):
    rng = np.random.default_rng(seed)
    lam = np.r_[np.sort(rng.uniform(0, 1, n - p)), np.linspace(*top, p)]
    U = np.linalg.qr(rng.standard_normal((n, n)))[0]
    return (U * lam) @ U.T, lam, rng


def proj(X, p):
    w, V = np.linalg.eigh(0.5 * (X + X.T)); Q = V[:, -p:]
    return Q @ Q.T


def step(A, Q, eta, p):
    G = Q @ A @ (np.eye(len(A)) - Q)
    return proj(Q + eta * (G + G.T), p)


def main():
    res = []
    for n, p, top, seed, es in RUNS:
        A, lam, rng = matrix(n, p, top, seed)
        lamS = np.sort(lam); g = lamS[n - p] - lamS[n - p - 1]; s = lamS[-1] - lamS[0]
        eta = es / s; qs = max(abs(1 - eta * g), abs(1 - eta * s))
        w, V = np.linalg.eigh(A); Pstar = V[:, -p:] @ V[:, -p:].T
        # start: rotate P* by a random tangent perturbation of Frobenius norm 1e-2
        D = rng.standard_normal((n, n)); E = Pstar @ D @ (np.eye(n) - Pstar); E = E + E.T
        Q = proj(Pstar + 1e-2 * E / np.linalg.norm(E), p)
        err = [np.linalg.norm(Q - Pstar)]; ratios = []
        for k in range(20000):
            Q = step(A, Q, eta, p); e = np.linalg.norm(Q - Pstar)
            ratios.append(e / err[-1]); err.append(e)
            if e < 1e-11:
                break
        err = np.array(err); ratios = np.array(ratios)
        idx = np.where(err[:-1] < 1e-4)[0]
        q_obs = float(np.exp(np.mean(np.log(ratios[idx])))) if idx.size else float("nan")
        q_max = float(ratios[idx].max()) if idx.size else float("nan")
        Ceta = qs ** 2 / np.sqrt(2) + 2 * np.sqrt(2) * (1 + 2 * eta * s)
        # Lemma 5.5: ||T(Q) - P*|| <= q_* ||Q - P*|| + C_eta ||Q - P*||^2 whenever ||Q - P*|| <= (2 sqrt(1 + eta s))^-1
        inside = err[:-1] <= 1 / (2 * np.sqrt(1 + eta * s))
        lemma_viol = int(np.sum(inside & (err[1:] > qs * err[:-1] + Ceta * err[:-1] ** 2 + 1e-15)))
        q = (1 + qs) / 2; r = min(1 / (2 * np.sqrt(1 + eta * s)), (q - qs) / Ceta)
        row = dict(n=n, p=p, gap=float(g), spread=float(s), eta_s=es, q_star=float(qs), q_observed=q_obs,
                   rel_dev=float(abs(q_obs - qs) / qs), max_step_ratio=q_max, steps=len(ratios),
                   radius_r=float(r), g_over_19s=float(g / (19 * s)), C_eta=float(Ceta), lemma55_violations=lemma_viol)
        res.append(row)
        print("n %4d p %2d g %.3f s %.3f eta*s %.2f  q* %.4f  observed %.4f (dev %.2f%%)  max step %.4f  r %.2e  Lemma 5.5 violations %d"
              % (n, p, g, s, es, qs, q_obs, 100 * row["rel_dev"], q_max, r, lemma_viol), flush=True)
    print("largest relative deviation: %.2f%%" % (100 * max(r["rel_dev"] for r in res)))
    json.dump(res, open(os.path.join(OUT, "rate_check.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
