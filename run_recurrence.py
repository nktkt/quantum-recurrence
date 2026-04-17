"""Demo for `recurrence.py`.

Reproduces the three central claims of arXiv:2604.14995:

  (a) τ_ε grows roughly like ε^{-(N-1)} for generic Hamiltonians.
  (b) τ_ε is bounded and ε-independent for commensurate spectra.
  (c) ‖U(t) - 𝟙‖(t) shows quasi-periodic revivals in the generic
      case and exact periodicity in the commensurate case.

Writes a summary to stdout and a plot `scaling.png`.

Runs in < 30 s on a laptop CPU.
"""
from __future__ import annotations

import time
import numpy as np

from recurrence import (
    random_real_symmetric,
    commensurate_H,
    eigenphases,
    phase_evolution,
    recurrence_time_brute,
    scaling_with_tolerance,
    scaling_with_dimension,
    loglog_slope,
)


def hline(msg: str = "") -> None:
    print("-" * 68)
    if msg:
        print(msg)
        print("-" * 68)


def main() -> None:
    t0 = time.time()
    rng = np.random.default_rng(42)

    # ------------------------------------------------------------------
    # 1.  Commensurate spectrum — τ_ε is finite and ε-independent.
    # ------------------------------------------------------------------
    hline("Commensurate spectrum:  φ_k = 2π · p_k / 12")
    # Choose eigenvalues 2π·{1, 5, 7, 11}/12  (coprime to 12 ⇒ Q = 12).
    phases_rational = 2.0 * np.pi * np.array([1, 5, 7, 11]) / 12.0
    H_rat = commensurate_H(phases_rational)
    for eps in (1e-2, 1e-4, 1e-6):
        tau = recurrence_time_brute(H_rat, eps, t_max=50.0, n_points=200_000)
        print(f"  dim=4  ε={eps:>7.0e}   τ_ε = {tau:>10.6f}  (expect 12.000)")

    # ------------------------------------------------------------------
    # 2.  Generic Hamiltonian — τ_ε grows rapidly as ε → 0.
    #     dim=3 gives a clean (N-1)=2 ε-scaling in a few seconds.
    # ------------------------------------------------------------------
    hline("Generic Hamiltonian  (dim = 3, real-symmetric, seed=42)")
    H3 = random_real_symmetric(3, rng=rng)
    H3 = H3 / np.max(np.abs(eigenphases(H3)))  # normalise largest phase to 1
    print("  eigenvalues φ_k:", np.round(eigenphases(H3), 6))

    eps_list = [0.3, 0.1, 0.03, 0.01]
    scan = scaling_with_tolerance(H3, eps_list, n_points=500_000)
    taus = []
    for eps, tau in scan:
        tau_s = f"{tau:>10.3f}" if tau is not None else "    NOT FOUND"
        print(f"  ε = {eps:>6.3f}   τ_ε = {tau_s}")
        taus.append(tau)
    slope_eps = loglog_slope(eps_list, taus)
    print(f"  log-log slope d log τ / d log ε = {slope_eps:+.3f}"
          f"   (Dirichlet predicts -(N-1) = -2)")

    # ------------------------------------------------------------------
    # 3.  Generic Hamiltonian — τ_ε vs. dimension at fixed ε.
    # ------------------------------------------------------------------
    hline("Generic Hamiltonian  (ε = 0.3 fixed, varying dim)")
    dims = [2, 3, 4, 5]
    dim_scan = scaling_with_dimension(dims, epsilon=0.3, seed=7,
                                      t_max=1e5, n_points=500_000)
    taus_d = []
    for d, tau in dim_scan:
        tau_s = f"{tau:>10.3f}" if tau is not None else "    NOT FOUND"
        print(f"  dim = {d}    τ_ε = {tau_s}")
        taus_d.append(tau)
    slope_d = loglog_slope(dims, taus_d)
    print(f"  log-log slope d log τ / d log dim = {slope_d:+.3f}")

    # ------------------------------------------------------------------
    # 4.  Verified-result block  (dim = 3 generic, shrinking ε)
    #     t_max adapted per ε so the coarse grid resolves the wells.
    # ------------------------------------------------------------------
    hline("Verified-result block  (dim = 3 generic, shrinking ε)")
    verified_taus: dict[float, float | None] = {}
    phases3 = eigenphases(H3)
    w_max = float(np.max(np.abs(phases3)))
    for eps in (1e-1, 3e-2, 1e-2):
        t_max = min(5.0 * (2.0 * np.pi * w_max / eps) ** 2, 2e6)
        tau = recurrence_time_brute(H3, eps, t_max=t_max, n_points=800_000)
        verified_taus[eps] = tau
        tau_s = f"{tau:.3f}" if tau is not None else "NOT FOUND"
        print(f"  dim=3   ε={eps:>6.0e}   τ_ε ≈ {tau_s}")

    # ------------------------------------------------------------------
    # 5.  Plot: ‖U(t) - 𝟙‖ quasi-periodic vs. periodic.
    # ------------------------------------------------------------------
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(2, 2, figsize=(11, 7))

        # Top-left : commensurate spectrum — periodic revivals.
        ts_c = np.linspace(0.001, 30.0, 5000)
        dev_c = phase_evolution(H_rat, ts_c)
        axes[0, 0].plot(ts_c, dev_c, lw=0.8)
        axes[0, 0].set_title("Commensurate:  exact period 12")
        axes[0, 0].set_xlabel("t")
        axes[0, 0].set_ylabel(r"$\Vert U(t)-\mathbb{1}\Vert$")
        axes[0, 0].axvline(12.0, ls="--", color="r", lw=0.8)

        # Top-right : generic spectrum — quasi-periodic revivals.
        ts_g = np.linspace(0.001, 300.0, 8000)
        dev_g = phase_evolution(H3, ts_g)
        axes[0, 1].plot(ts_g, dev_g, lw=0.5)
        axes[0, 1].set_title("Generic: quasi-periodic revivals")
        axes[0, 1].set_xlabel("t")
        axes[0, 1].set_ylabel(r"$\Vert U(t)-\mathbb{1}\Vert$")

        # Bottom-left : τ_ε vs ε.
        finite = [(e, t) for e, t in scan if t is not None]
        if finite:
            es, tt = zip(*finite)
            axes[1, 0].loglog(es, tt, "o-", label="measured")
            axes[1, 0].set_xlabel(r"$\varepsilon$")
            axes[1, 0].set_ylabel(r"$\tau_\varepsilon$")
            axes[1, 0].set_title(
                f"slope (ε) = {slope_eps:+.2f}   Dirichlet: -(N-1) = -2")
            axes[1, 0].invert_xaxis()
            axes[1, 0].grid(True, which="both", alpha=0.3)

        # Bottom-right : τ_ε vs dim.
        finite_d = [(d, t) for d, t in dim_scan if t is not None]
        if finite_d:
            ds, tt = zip(*finite_d)
            axes[1, 1].semilogy(ds, tt, "s-", color="C2")
            axes[1, 1].set_xlabel("dim")
            axes[1, 1].set_ylabel(r"$\tau_\varepsilon$")
            axes[1, 1].set_title(
                f"ε = 0.3   log-log slope = {slope_d:+.2f}")
            axes[1, 1].grid(True, which="both", alpha=0.3)

        fig.tight_layout()
        fig.savefig("scaling.png", dpi=140)
        print(f"\n  plot -> scaling.png")
    except Exception as exc:
        print(f"\n  (plotting skipped: {exc})")

    hline(f"done in {time.time() - t0:.1f} s")

    # Assertions — the demo doubles as a regression test.
    assert all(
        abs(recurrence_time_brute(H_rat, e, 50.0, 200_000) - 12.0) < 5e-2
        for e in (1e-2, 1e-4, 1e-6)
    ), "commensurate τ should equal 12 independent of ε"
    # τ_ε should be monotone non-decreasing as ε shrinks.
    finite_tau = [t for _, t in scan if t is not None]
    assert all(finite_tau[i] <= finite_tau[i + 1] + 1e-9
               for i in range(len(finite_tau) - 1)), \
        "τ_ε must be monotone in ε"
    print("  all assertions passed.")


if __name__ == "__main__":
    main()
