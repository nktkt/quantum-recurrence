# Quantum Recurrence

Mathematically faithful NumPy reference implementation of
**["Recurrence Time for Finite Quantum Systems"](https://arxiv.org/abs/2604.14995)**.

Given a finite-dimensional Hamiltonian `H` with eigenvalues `{φ_k}`,
the *recurrence time with tolerance ε* is the first time at which
`exp(-iHt)` returns to the identity in operator norm, after the
orbit has actually moved:

```
τ_ε  =  inf { t > t_* :  ‖ exp(-iHt) - 𝟙 ‖  <  ε }
```

The paper's central result bounds `τ_ε` via *simultaneous Diophantine
approximation* of the phases `{φ_k/2π}`: there is always a
`t ≤ Q^{N-1}` (with `Q = ⌈2π/ε⌉`) at which every state simultaneously
returns to within ε. Consequences:

- **Commensurate spectrum** (all `φ_k/2π` rational with common denominator Q): `τ_ε = Q` exactly, independent of ε for ε small enough.
- **Generic spectrum** (irrationally-related eigenvalues): `τ_ε` grows *polynomially* in `1/ε` with exponent `N-1`, and **exponentially in the dimension `N`**.

## Paper -> code mapping

| Paper element | Location in code |
|---|---|
| Eq. (1)  definition `τ_ε = inf{ t : ‖U(t)-𝟙‖ < ε }` | `recurrence.py::recurrence_time_brute` |
| Eq. (2)  `‖U(t)-𝟙‖ = 2·max_k |sin(φ_k t / 2)|` | `recurrence.py::spectral_norm_dev` |
| Eq. (3)  simultaneous Diophantine constraint `|φ_k t mod 2π| < ε` | implicit in the spectral-norm formula |
| Theorem 1 / Dirichlet upper bound `τ_ε ≤ Q^{N-1}` | `recurrence.py::dirichlet_upper_bound` |
| Scaling `τ_ε ~ ε^{-(N-1)}` for generic spectra | `recurrence.py::scaling_with_tolerance` |
| Scaling `τ_ε` vs dimension at fixed ε | `recurrence.py::scaling_with_dimension` |
| Commensurate vs. generic demo | `run_recurrence.py` |
| Quasi-periodic revival curve `‖U(t)-𝟙‖(t)` | `recurrence.py::phase_evolution` |

### The two equations that matter

```
Eq. 1 (definition) :
    τ_ε = inf { t > t_* :  ‖ U(t) - 𝟙 ‖ < ε }

Eq. 2 (spectral-norm formula — the numerical workhorse) :
    ‖ exp(-iHt) - 𝟙 ‖  =  max_k | exp(-i φ_k t) - 1 |
                        =  2 · max_k | sin(φ_k t / 2) |
```

`t_*` is the first time the orbit has *substantially* departed from
the identity (we use `‖U-𝟙‖ ≥ 1`). Without this gate every `t → 0⁺`
would trivially satisfy (1).

### The Diophantine connection

`‖U(t) - 𝟙‖ < ε` happens iff **every** normalised phase
`α_k = φ_k / 2π` satisfies

```
| t α_k - (nearest integer) |  <  ε / (2π)        for all k.
```

That is the *simultaneous rational approximation* problem. Dirichlet's
pigeon-hole theorem then gives the worst-case bound
`τ_ε ≤ Q^{N-1}` with `Q = ⌈2π/ε⌉`.

## Run

```bash
uv venv .venv --python 3.12
uv pip install --python .venv/bin/python numpy matplotlib
./.venv/bin/python run_recurrence.py
```

Completes in roughly 7 s on an M-series Mac.

## Verified result (seed 42, eigenvalues normalised so `max|φ_k| = 1`)

**Commensurate spectrum** `φ = 2π·{1, 5, 7, 11}/12`  (dim = 4):

| ε | τ_ε | expected |
|---|---|---|
| 1e-2 | 11.9985 | 12.000 |
| 1e-4 | 12.0000 | 12.000 |
| 1e-6 | 12.0000 | 12.000 |

τ_ε is **independent of ε** — as the theory predicts for rational phases.

**Generic spectrum** (real-symmetric random `H`, dim = 3,
`φ ≈ [-1.000, -0.061, 0.321]`):

| ε | τ_ε (measured) |
|---|---|
| 3e-1 | 722.58 |
| 1e-1 | 7 137.60 |
| 3e-2 | 31 032.67 |
| 1e-2 | 147 302.99 |

Least-squares fit `log τ_ε = a · log ε + b` gives

```
d log τ_ε / d log ε  =  -1.53       (Dirichlet predicts -(N-1) = -2)
```

**Generic spectrum, dimension scaling** (ε = 0.3, GUE, seed 7):

| dim | τ_ε |
|---|---|
| 2 |        87.80 |
| 3 |     1 068.00 |
| 4 |     4 146.80 |
| 5 |    27 143.20 |

```
d log τ_ε / d log dim  =  +6.07     (rapidly super-polynomial, consistent
                                     with exponential in dim at fixed ε)
```

The demo also asserts τ is monotone non-decreasing in ε and that the
commensurate case reproduces 12.0 to within the grid step.

## Public API

```python
from recurrence import (
    random_gue, random_real_symmetric, commensurate_H,  # sample H
    eigenphases,                 # sorted real eigenvalues {φ_k}
    spectral_norm_dev,           # ‖U(t) - 𝟙‖, Eq. (2)  (vectorised in t)
    recurrence_time_brute,       # τ_ε by two-pass grid search + refine
    dirichlet_upper_bound,       # paper's Q^{N-1} envelope
    phase_evolution,             # ‖U(t) - 𝟙‖ on a time array
    return_amplitude,            # |tr U(t)| / dim
    scaling_with_tolerance,      # τ_ε(ε) at fixed H
    scaling_with_dimension,      # τ_ε(dim) at fixed ε
    loglog_slope,                # log-log least-squares slope helper
)
```

Minimal use:

```python
import numpy as np
from recurrence import random_real_symmetric, recurrence_time_brute

rng = np.random.default_rng(42)
H = random_real_symmetric(4, rng)
H = H / np.max(np.abs(np.linalg.eigvalsh(H)))
tau = recurrence_time_brute(H, epsilon=0.1, t_max=1e5, n_points=500_000)
print(tau)
```

## Commensurate vs. generic: why they look so different

For a commensurate spectrum `‖U(t) - 𝟙‖(t)` is strictly periodic: the
curve touches zero at every integer multiple of the period `Q`.
For a generic spectrum the curve is only *quasi-periodic*: it returns
arbitrarily close to zero, but only at times that solve a
simultaneous Diophantine problem whose depth grows as `ε → 0`. See
`scaling.png` for side-by-side plots.

## Why a brute-force grid is faithful (for small N)

`‖U(t) - 𝟙‖ = 2 max_k |sin(φ_k t / 2)|` is a cheap `O(N)` scalar
evaluation, and we know a priori from Dirichlet that `τ_ε ≤ Q^{N-1}`
with `Q ≈ 2π/ε`. For `N ≤ 5` and `ε ≥ 10^{-2}` the search space
`Q^{N-1}` fits comfortably in a million-sample grid plus a
narrow-well refinement pass. For larger `N` the right tool is
lattice-reduction (LLL) on the vector `(α_1, …, α_{N-1}, 1)` — an
extension point but not needed to verify the paper's qualitative
claims.

## Citation

```
@article{quantum-recurrence-2026,
  title   = {Recurrence Time for Finite Quantum Systems},
  journal = {arXiv preprint arXiv:2604.14995},
  year    = {2026}
}
```

## License

MIT.
