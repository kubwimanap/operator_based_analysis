# Sharp residual certificates for approximate orthogonal projectors

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24251442.svg)](https://doi.org/10.5281/zenodo.24251442)

Code, data and results for

> P. Kubwimana, B. Prabhakar Reddy, J. M. Mkenyeleye. *Sharp residual certificates for approximate orthogonal projectors: density-matrix purification and lazy re-projection.* Manuscript submitted to *Afrika Matematika*, 2026.

Release 1.1.0 of this folder reproduces every table, figure and numerical statement of that manuscript. All Zenodo versions: [10.5281/zenodo.24251442](https://doi.org/10.5281/zenodo.24251442). Earlier preprint (folders `../python`, `../matlab`, `../results`): Research Square [10.21203/rs.3.rs-10428281/v1](https://doi.org/10.21203/rs.3.rs-10428281/v1).

## Main result

For every symmetric matrix `A` with residual `ρ = ‖A² − A‖_F < 1/4`, the Frobenius distance `δ(A)` to the nearest orthogonal projector satisfies

```
ψ(ρ) = 2ρ / (1 + √(1 + 4ρ))  ≤  δ(A)  ≤  2ρ / (1 + √(1 − 4ρ)) = φ(ρ),
```

both bounds being attained (Theorem 4.2); the same holds in every unitarily invariant norm (Theorem 4.11). The certificate is made rigorous in floating point (Proposition 4.8) and used for certified lazy re-projection (Algorithm 1) and certified canonical purification (Proposition 5.6).

## Manuscript item → script

| Manuscript item | Command | Output in `results/` |
|---|---|---|
| Table 1 (known cases) | `python exps.py sharp` | `sharp.json` |
| Figure 1, Table S2 (perturbation types) | `python exps.py cert`, `python figures.py` | `cert.json`, `figures/fig1_certificate.png` |
| Table S1 (sensitivity to n, p) | `python exps.py sens` | `sens.json` |
| Rounding floor, Proposition 4.8 | `python exps.py floor` | `floor.json` |
| Table S3 (computed projectors) | `python exps.py computed` | `computed.json` |
| Remark 4.12 (88,147 Schatten-norm tests) | `python schatten_check.py` | `schatten.json` |
| Table 2(a), Lemma 5.3 | `python exps2.py shift` | `shift.json` |
| Table 2(b), Theorem 5.4 | `python exps2.py accuracy` | `accuracy.json` |
| Lemma 5.5 (rate q*, explicit radius) | `python rate_check.py` | `rate_check.json` |
| Table SM1 (benchmarks, double and single) | `python exps.py bench` | `bench.json` |
| Step-size and tolerance sensitivity | `python exps.py sens_alg` | `sens_alg.json` |
| Table 3, Table SM2, Table S4 (policies) | `python exps2.py baselines` | `baselines.json` |
| Table SM3 (wall-clock, n = 1000) | `python exps2.py time2 --seeds 10` | `time2.json` (run alone; about 1 hour) |
| Figure 2 | `python exps.py trace`, `python figures.py` | `trace.json`, `figures/fig2_lazy.png` |
| Table 4 (certified purification) | `python purification.py` | `purification.json`, `purification_iterates.csv` |
| Section 6.2, Theorem 4.13 (oblique idempotents, 900 non-symmetric tests); Section 6.4 (self-consistent Fock objective); Section 6.5, Corollary 5.7 (truncated purification) | `python run_upgrades_v1_1_0.py` | `upgrades_output.txt` |
| Worked example on a fixed projector | `python check_dataset.py` | `dataset.json`, `dataset_certificate_checks.csv` |

Run everything with `./run_all.sh` (Python 3.9+, `pip install -r requirements.txt`). All randomness is seeded; only timings depend on the machine. For bit-identical results set `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1`, as `run_all.sh` does: multithreaded BLAS changes the last digits.

## Data

`data/A.csv`, `data/Q.csv`, `data/P.csv`: a 100 × 10 Gaussian matrix `A`, the orthonormal factor `Q` of its QR factorisation and the rank-10 projector `P = QQᵀ` (full double precision). `check_dataset.py` evaluates every certificate of the paper on this fixed instance (for `P`: ρ = 3.3e-15, exact distance 3.6e-15, floating-point certificate φ(ρ₊) = 1.1e-13). Because all quantities are unitarily invariant, any rank-10 projector of order 100 gives the same statistics; the files are a shareable worked example, not an additional experiment.

## Changes in release 1.1.0 (December 2026)

* New scripts: `run_upgrades_v1_1_0.py` (Theorem 4.13, the self-consistent Fock experiment and truncated purification; its own SplitMix64 generator makes the test matrices identical across platforms), `purification.py` (Table 4), `schatten_check.py` (Remark 4.12), `rate_check.py` (Lemma 5.5), `check_dataset.py` and `data/` (worked example).
* `exps.py`: the rank guard in `cert_skip` now uses the computed norm of the previous iterate and the factor 1 − γ₂₀, exactly as line 5 of Algorithm 1 in the manuscript. The guard never fired, and all published numbers are unchanged.
* `exps2.py` finds `exps.py` from any working directory.
* All results are written to `certificate/results/` (release 1.0.0 wrote the JSON files to the top-level `results/` folder).
* Titles in this README, the docstrings and `.zenodo.json` updated to the manuscript title.

Release 1.0.0 (November 2026) accompanied an earlier version of the manuscript; its tables are numbered differently.
