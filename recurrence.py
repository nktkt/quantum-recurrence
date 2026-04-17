"""
Recurrence time for finite-dimensional quantum systems.

Faithful numerical reference for

    "Recurrence Time for Finite Quantum Systems", arXiv:2604.14995.

Definition (paper, § Introduction).  Given a finite-dimensional unitary
`U` (or a time-independent Hamiltonian `H` with `U(t) = exp(-i H t)`),
the recurrence time with tolerance ε is the first time at which every
state has returned after the orbit has *substantially* departed:

        τ_ε  =  inf { t > t_* :   ‖ U(t) - 𝟙 ‖  <  ε },              (1)

where `t_*` is any time at which the system has already deviated far
from the identity (the paper's wording: "at least one state has
deviated significantly during this interval").  In code we use the
first local maximum `t_*` above a threshold `Δ_* ≥ 1` — i.e. the
orbit has reached roughly half-revolution at least once.

The spectral norm of `U(t) - 𝟙` equals

        ‖ U(t) - 𝟙 ‖  =  max_k | exp(-i φ_k t) - 1 |                 (2)
                      =  2 · max_k | sin(φ_k t / 2) |

where {φ_k} are the eigenvalues (= phases, in the discrete case) of H.
For (1) to hold, *every* phase must satisfy

        | φ_k t  mod  2π |  <  ε                for all k,           (3)

which is the simultaneous Diophantine approximation of the real
numbers {φ_k / 2π} by a common rational with denominator 1/t.

Consequences (paper, Theorem 1 / Dirichlet):
  - For commensurate spectra (all φ_k / 2π rational with common
    denominator Q), τ_ε is independent of ε for ε small enough.
  - For generic (irrational-ratio) spectra,

        τ_ε  =  O( ε^(-(N-1)) )             as ε → 0                 (4)

    where N is the number of distinct eigenvalues.  The exponent on
    dimension is likewise (dim - 1).

This module implements:
  * `spectral_norm_dev(H, t)`         - (2).
  * `recurrence_time_brute(H, ε, ...)` - direct search on a fine time
                                         grid; exact, transparent,
                                         O(T_max · dim) per trial.
  * `recurrence_time_dirichlet(H, ε)`  - Dirichlet-pigeon-hole upper
                                         bound Q^{N-1} where 1/Q < ε.
  * `phase_evolution(H, ts)`          - helper for plotting quasi-periodic
                                         revivals.
  * `commensurate_H(...)`, `random_gue(...)` for the two regimes.

All routines are `numpy`-only.
"""
from __future__ import annotations

import numpy as np
from typing import Iterable, Sequence


# ----------------------------------------------------------------------
# Sampling Hamiltonians
# ----------------------------------------------------------------------
def random_gue(dim: int, rng: np.random.Generator | None = None) -> np.ndarray:
    """Gaussian-Unitary-Ensemble Hermitian matrix of size `dim`.

    H = (A + A†)/2 with A ~ CN(0, I). Eigenvalue gaps are (almost surely)
    irrationally related, so τ_ε exhibits the generic scaling (4).
    """
    rng = rng or np.random.default_rng(0)
    A = rng.standard_normal((dim, dim)) + 1j * rng.standard_normal((dim, dim))
    return 0.5 * (A + A.conj().T)


def random_real_symmetric(dim: int, rng: np.random.Generator | None = None) -> np.ndarray:
    """Real symmetric (GOE) - same qualitative behaviour, purely real."""
    rng = rng or np.random.default_rng(0)
    A = rng.standard_normal((dim, dim))
    return 0.5 * (A + A.T)


def commensurate_H(phases: Sequence[float]) -> np.ndarray:
    """Diagonal Hamiltonian with the supplied eigenvalues.

    If every `phases[k] = 2π p_k / Q` with `p_k, Q` integers, then
    `U(Q) = 𝟙` exactly: τ_ε = Q for every ε > 0.
    """
    return np.diag(np.asarray(phases, dtype=float))


# ----------------------------------------------------------------------
# Core observable: ‖ U(t) - 𝟙 ‖
# ----------------------------------------------------------------------
def eigenphases(H: np.ndarray) -> np.ndarray:
    """Sorted real eigenvalues of a Hermitian matrix."""
    w = np.linalg.eigvalsh(H)
    return np.sort(w.real)


def spectral_norm_dev(phases: np.ndarray, t: float | np.ndarray) -> np.ndarray:
    """‖exp(-i H t) - 𝟙‖ = 2·max_k |sin(φ_k t / 2)|      -- Eq. (2).

    Vectorised over `t`.
    """
    t = np.atleast_1d(np.asarray(t, dtype=float))
    # shape: (|t|, N)
    s = np.sin(0.5 * np.outer(t, phases))
    return 2.0 * np.max(np.abs(s), axis=1)


# ----------------------------------------------------------------------
# Brute-force recurrence time (exact on the sampled grid)
# ----------------------------------------------------------------------
def recurrence_time_brute(
    H: np.ndarray,
    epsilon: float,
    t_max: float,
    n_points: int = 200_000,
    departure_threshold: float = 1.0,
    refine: bool = True,
) -> float | None:
    """First `t ∈ (0, t_max]` where ‖U(t) - 𝟙‖ < ε, by grid search.

    Per the paper's wording the orbit must first have "deviated
    significantly": we require the deviation to exceed
    `departure_threshold` (default 1.0; note `‖U-𝟙‖ ≤ 2`) before the
    first sub-ε crossing is accepted.  Without this gate every t→0
    would trivially satisfy (1).

    Uses a two-pass strategy: a coarse scan locates local minima of
    ‖U-𝟙‖, then each candidate minimum is refined on a fine
    sub-grid.  This resolves narrow sub-ε wells that a single-pass
    grid would miss.

    Returns `None` if no such t is found on the grid.
    """
    phases = eigenphases(H)
    ts = np.linspace(t_max / n_points, t_max, n_points)

    # Pass 1 : coarse scan collects (i) the first departure index
    #          and (ii) all local minima below 5·ε (candidate wells).
    dev = spectral_norm_dev(phases, ts)
    above = np.where(dev >= departure_threshold)[0]
    if not above.size:
        return None
    start_idx = above[0]

    # cheap direct hit
    tail = dev[start_idx:]
    direct = np.where(tail < epsilon)[0]
    if direct.size:
        return float(ts[start_idx + direct[0]])

    if not refine:
        return None

    # Pass 2 : refine around the most promising minima.
    # Find local minima of `dev` in [start_idx+1, n_points-1].
    left = dev[start_idx:-2]
    mid  = dev[start_idx + 1:-1]
    right = dev[start_idx + 2:]
    mins = np.where((mid < left) & (mid < right))[0] + start_idx + 1
    # Only refine wells whose coarse-grid value is within a few
    # grid-steps of ε.  A well centred between grid points can read
    # ~ (grid step · max φ) higher than its true minimum, so we
    # refine any coarse-min below max(15·ε, 3·grid_step).
    dt = ts[1] - ts[0]
    w_max = float(np.max(np.abs(phases)))
    cutoff = max(15.0 * epsilon, 3.0 * dt * w_max, 0.05)
    mins = mins[dev[mins] < cutoff]
    for i in mins:
        t_lo = ts[max(i - 1, 0)]
        t_hi = ts[min(i + 1, n_points - 1)]
        n_fine = 8000
        ts_f = np.linspace(t_lo, t_hi, n_fine)
        dev_f = spectral_norm_dev(phases, ts_f)
        hits = np.where(dev_f < epsilon)[0]
        if hits.size:
            return float(ts_f[hits[0]])
    return None


# ----------------------------------------------------------------------
# Dirichlet upper bound (paper's main analytic ingredient)
# ----------------------------------------------------------------------
def dirichlet_upper_bound(phases: np.ndarray, epsilon: float) -> float:
    """Dirichlet-pigeonhole upper bound on τ_ε.

    The paper uses simultaneous Diophantine approximation: for N real
    numbers α_k = φ_k / (2π) and any integer Q ≥ 2, there exist
    integers p_k and t ∈ {1,…,Q^{N-1}} with |t α_k - p_k| ≤ 1/Q.
    Choosing Q = ceil(2π/ε) gives ‖U(t) - 𝟙‖ ≲ ε.

    This is an *upper bound*: the true τ_ε is often much smaller.
    """
    N = len(phases)
    if N <= 1:
        return 2.0 * np.pi / max(np.abs(phases[0]), 1e-30) if N == 1 else 1.0
    Q = int(np.ceil(2.0 * np.pi / epsilon))
    # Q^{N-1} can blow up — clamp for display.
    exponent = N - 1
    if exponent * np.log10(max(Q, 2)) > 18:
        return float("inf")
    return float(Q ** exponent)


# ----------------------------------------------------------------------
# Convenience: trace the return-amplitude curve
# ----------------------------------------------------------------------
def return_amplitude(H: np.ndarray, ts: np.ndarray) -> np.ndarray:
    """|<ψ₀|exp(-iHt)|ψ₀>| averaged over the computational basis
    — equivalently |tr U(t)| / dim for the uniform mixture.

    Useful for drawing quasi-periodic revivals.
    """
    phases = eigenphases(H)
    # tr U(t) / d = (1/d) Σ_k exp(-i φ_k t)
    return np.abs(np.exp(-1j * np.outer(ts, phases)).mean(axis=1))


def phase_evolution(H: np.ndarray, ts: np.ndarray) -> np.ndarray:
    """‖U(t) - 𝟙‖ evaluated on a time grid (for plotting)."""
    return spectral_norm_dev(eigenphases(H), ts)


# ----------------------------------------------------------------------
# Scaling experiments
# ----------------------------------------------------------------------
def scaling_with_tolerance(
    H: np.ndarray,
    epsilons: Iterable[float],
    t_max_factor: float = 3.0,
    n_points: int = 500_000,
) -> list[tuple[float, float | None]]:
    """τ_ε for a sequence of shrinking tolerances, fixed H.

    For the Dirichlet/generic regime we expect τ_ε ~ ε^{-(N-1)} so
    a log-log slope of N-1.
    """
    phases = eigenphases(H)
    N = len(phases)
    w_max = float(np.max(np.abs(phases)))
    # Heuristic t_max scale: Dirichlet bound  (2π w_max / ε)^{N-1},
    # times a safety factor, clipped.
    eps = list(epsilons)
    out = []
    for e in eps:
        scale = (2.0 * np.pi * w_max / e) ** (N - 1)
        t_max = min(t_max_factor * scale, 5e7)
        tau = recurrence_time_brute(H, e, t_max=t_max, n_points=n_points)
        out.append((e, tau))
    return out


def scaling_with_dimension(
    dims: Iterable[int],
    epsilon: float,
    seed: int = 0,
    t_max: float = 5e5,
    n_points: int = 400_000,
) -> list[tuple[int, float | None]]:
    """τ_ε vs. dimension for random GUE Hamiltonians, fixed ε."""
    rng = np.random.default_rng(seed)
    out = []
    for d in dims:
        H = random_gue(d, rng=rng)
        # Normalise so the largest phase is ~1 — isolates the
        # dimension dependence from a trivial energy rescaling.
        H = H / np.max(np.abs(eigenphases(H)))
        tau = recurrence_time_brute(H, epsilon, t_max=t_max, n_points=n_points)
        out.append((d, tau))
    return out


def loglog_slope(xs: Sequence[float], ys: Sequence[float]) -> float:
    """Least-squares slope of log y vs log x (dropping None/inf)."""
    x = np.array([a for a, b in zip(xs, ys) if b is not None and np.isfinite(b)])
    y = np.array([b for a, b in zip(xs, ys) if b is not None and np.isfinite(b)])
    if len(x) < 2:
        return float("nan")
    lx, ly = np.log(x), np.log(y)
    slope, _ = np.polyfit(lx, ly, 1)
    return float(slope)


__all__ = [
    "random_gue",
    "random_real_symmetric",
    "commensurate_H",
    "eigenphases",
    "spectral_norm_dev",
    "recurrence_time_brute",
    "dirichlet_upper_bound",
    "return_amplitude",
    "phase_evolution",
    "scaling_with_tolerance",
    "scaling_with_dimension",
    "loglog_slope",
]
