#!/usr/bin/env python3
"""Validate the integrated transient-Liouvillian ENAQT calculation.

Place this file in the same directory as quanres_qutip_sim.py and run:
    python enaqt_method_validation.py

The simulation source is imported but never modified. The legacy calculation
reproduces the original five-state QuTiP propagation, while the new calculation
uses a 3-state integrated transient Liouvillian.

Default run: 18 comparisons (6 configurations x 3 dephasing rates).
Optional full sweep: add --full-grid to test the 22-point ENAQT grid as well.
A CSV report is written to enaqt_validation_results.csv.
"""

from __future__ import annotations

import argparse
import csv
import math
import sys
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np


# Find the user's original simulation in the same folder as this validator.
SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

try:
    import quanres_qutip_sim as sim
except Exception as exc:  # give a useful error instead of a long import traceback
    raise SystemExit(
        "Could not import quanres_qutip_sim.py. Put this validator in the same "
        "folder as that file and make sure its Python dependencies are installed.\n"
        f"Import error: {exc}"
    ) from exc

qt = sim.qt

# Numerical acceptance criteria. These are validation tolerances, not scientific
# parameters of the physical model.
TAIL_POP_TOL = 1.0e-6
MATCH_TOL = 2.0e-6
OLD_BALANCE_TOL = 1.0e-7
NEW_BALANCE_TOL = 1.0e-8
MAX_EXTENSION_ROUNDS = 5  # at most 32 times the original final time

DEFAULT_GAMMAS = [0.0, 1.4, 100.0]

# These are the exact five ENAQT variants plus the ordered/no-disorder control
# used by exp4_robustness() in quanres_qutip_sim.py.
VARIANTS = [
    ("default", {}),
    ("weaker trap 0.1", {"Gtrap": 0.1}),
    ("stronger loss 0.1", {"Gloss": 0.1}),
    ("reversed disorder", {"E": (-1.0, 0.5, 1.5)}),
    ("J=2", {"J": 2.0}),
    ("no-disorder control", {"disorder": False}),
]


def _operators_5(d: int = 5):
    """Return |i><j| operators for the five-state legacy model."""
    basis = [qt.basis(d, i) for i in range(d)]
    return lambda i, j: basis[i] * basis[j].dag()


def legacy_propagation(
    gphi: float,
    *,
    Gtrap: float = 0.5,
    Gloss: float = 0.02,
    J: float = 1.0,
    E: Tuple[float, float, float] = (1.5, 0.0, -1.0),
    disorder: bool = True,
    time_multiplier: float = 1.0,
) -> Dict[str, float]:
    """Run the original five-state model and return final probabilities.

    The Hamiltonian, collapse operators, and original time-horizon rule match
    enaqt_efficiency() in quanres_qutip_sim.py. time_multiplier only extends the
    final time when checking whether the legacy propagation has converged.
    """
    if gphi < 0 or Gtrap <= 0 or Gloss <= 0 or J == 0:
        raise ValueError("Require gphi >= 0, Gtrap > 0, Gloss > 0, and J != 0.")

    d = 5
    op = _operators_5(d)
    energies = E if disorder else (0.0, 0.0, 0.0)

    H = sum(energies[i] * op(i, i) for i in range(3))
    H += J * (op(0, 1) + op(1, 0) + op(1, 2) + op(2, 1))

    c_ops = [np.sqrt(Gtrap) * op(3, 2)]
    c_ops += [np.sqrt(Gloss) * op(4, i) for i in range(3)]
    if gphi > 0:
        c_ops += [np.sqrt(gphi) * op(i, i) for i in range(3)]

    # Preserve the exact time-horizon formula from the original function.
    original_tmax = max(400.0, 60.0 * gphi / max(J * J, 1.0e-15))
    tmax = original_tmax * time_multiplier
    tlist = np.linspace(0.0, tmax, 300)

    P_active = op(0, 0) + op(1, 1) + op(2, 2)
    result = sim.solve(
        H,
        qt.basis(d, 0),
        tlist,
        c_ops,
        [op(3, 3), op(4, 4), P_active],
    )

    return {
        "trap": float(np.real(result.expect[0][-1])),
        "loss": float(np.real(result.expect[1][-1])),
        "active": float(np.real(result.expect[2][-1])),
        "tmax": float(tmax),
        "original_tmax": float(original_tmax),
    }


def integrated_transient_liouvillian(
    gphi: float,
    *,
    Gtrap: float = 0.5,
    Gloss: float = 0.02,
    J: float = 1.0,
    E: Tuple[float, float, float] = (1.5, 0.0, -1.0),
    disorder: bool = True,
) -> Dict[str, float]:
    """Calculate asymptotic trap/loss probabilities with a 3-state linear solve.

    Trap and loss jumps are absorbing, so only their anticommutator terms act
    inside the transient three-site subspace. Dephasing remains a full Lindblad
    contribution. The integrated state X satisfies (-L_T) vec(X) = vec(rho0).
    """
    if gphi < 0 or Gtrap <= 0 or Gloss <= 0 or J == 0:
        raise ValueError("Require gphi >= 0, Gtrap > 0, Gloss > 0, and J != 0.")

    d = 3
    basis = [qt.basis(d, i) for i in range(d)]
    op = lambda i, j: basis[i] * basis[j].dag()
    energies = E if disorder else (0.0, 0.0, 0.0)

    H = sum(energies[i] * op(i, i) for i in range(3))
    H += J * (op(0, 1) + op(1, 0) + op(1, 2) + op(2, 1))

    c_deph = []
    if gphi > 0:
        c_deph = [np.sqrt(gphi) * op(i, i) for i in range(3)]

    # K contains the total instantaneous absorption rate from each active site.
    K = Gtrap * op(2, 2) + Gloss * qt.qeye(d)

    L_transient = qt.liouvillian(H, c_deph)
    L_transient -= 0.5 * (qt.spre(K) + qt.spost(K))

    rho0 = qt.ket2dm(basis[0])
    rho0_vec = qt.operator_to_vector(rho0).full().ravel()

    try:
        integrated_vec = np.linalg.solve(-L_transient.full(), rho0_vec)
    except np.linalg.LinAlgError as exc:
        raise RuntimeError(
            "The transient Liouvillian is singular for this parameter set. "
            "Check that trap and loss rates are strictly positive."
        ) from exc

    # QuTiP vectorizes operators by column stacking. The diagonal entries of
    # vec(X) for a 3x3 operator are therefore at positions 0, 4, and 8.
    integrated_diagonal = np.real(integrated_vec[[0, 4, 8]])
    eta_trap = Gtrap * integrated_diagonal[2]
    eta_loss = Gloss * float(np.sum(integrated_diagonal))

    return {
        "trap": float(eta_trap),
        "loss": float(eta_loss),
        "balance_error": float(abs(eta_trap + eta_loss - 1.0)),
    }


def _validate_one(
    label: str,
    params: dict,
    gphi: float,
) -> Dict[str, object]:
    """Compare legacy propagation (extended until converged) to linear solve."""
    # First compute the integrated-Liouvillian result.
    new = integrated_transient_liouvillian(gphi, **params)

    # Preserve the old solver and original final-time rule, extending only when
    # needed to make its residual active population negligible.
    old = None
    extension_round = 0
    for extension_round in range(MAX_EXTENSION_ROUNDS + 1):
        multiplier = 2.0 ** extension_round
        old = legacy_propagation(
            gphi, time_multiplier=multiplier, **params
        )
        old_balance_error = abs(
            old["trap"] + old["loss"] + old["active"] - 1.0
        )
        if old["active"] <= TAIL_POP_TOL and old_balance_error <= OLD_BALANCE_TOL:
            break

    assert old is not None
    trap_diff = abs(old["trap"] - new["trap"])
    loss_diff = abs(old["loss"] - new["loss"])
    max_diff = max(trap_diff, loss_diff)
    old_balance_error = abs(old["trap"] + old["loss"] + old["active"] - 1.0)
    tail_converged = old["active"] <= TAIL_POP_TOL
    old_balance_ok = old_balance_error <= OLD_BALANCE_TOL
    new_balance_ok = new["balance_error"] <= NEW_BALANCE_TOL

    if not tail_converged or not old_balance_ok:
        status = "INCONCLUSIVE"
    elif max_diff > MATCH_TOL or not new_balance_ok:
        status = "FAIL"
    else:
        status = "PASS"

    return {
        "variant": label,
        "gphi": gphi,
        "Gtrap": params.get("Gtrap", 0.5),
        "Gloss": params.get("Gloss", 0.02),
        "J": params.get("J", 1.0),
        "disorder": params.get("disorder", True),
        "legacy_tmax": old["tmax"],
        "legacy_trap": old["trap"],
        "integrated_trap": new["trap"],
        "trap_abs_diff": trap_diff,
        "legacy_loss": old["loss"],
        "integrated_loss": new["loss"],
        "loss_abs_diff": loss_diff,
        "legacy_active_residual": old["active"],
        "legacy_balance_error": old_balance_error,
        "integrated_balance_error": new["balance_error"],
        "extension_rounds": extension_round,
        "status": status,
    }


def run_validation(full_grid: bool = False, csv_path: Optional[Path] = None) -> int:
    """Run the representative 18 comparisons or the extended full-grid sweep."""
    if full_grid:
        gammas = sorted(set(DEFAULT_GAMMAS + np.logspace(-3, 2.5, 22).tolist()))
    else:
        gammas = DEFAULT_GAMMAS

    expected = len(VARIANTS) * len(gammas)
    print("=" * 112)
    print("ENAQT VALIDATION: legacy five-state propagation vs integrated transient-Liouvillian")
    print(f"QuTiP version: {getattr(qt, '__version__', 'unknown')}")
    print(f"Configurations: {len(VARIANTS)} | dephasing rates: {len(gammas)} | comparisons: {expected}")
    print(f"Tolerances: tail <= {TAIL_POP_TOL:.1e}, method difference <= {MATCH_TOL:.1e}, "
          f"new balance <= {NEW_BALANCE_TOL:.1e}")
    print("The original simulation file is imported read-only; no figures/videos are generated.")
    print("=" * 112)

    rows = []
    for label, params in VARIANTS:
        print(f"\n[{label}]")
        for gphi in gammas:
            try:
                row = _validate_one(label, params, float(gphi))
            except Exception as exc:
                row = {
                    "variant": label,
                    "gphi": float(gphi),
                    "status": "ERROR",
                    "error": f"{type(exc).__name__}: {exc}",
                }
            rows.append(row)

            if row["status"] == "ERROR":
                print(f"gamma={gphi:10.5g} | ERROR | {row['error']}")
            else:
                print(
                    f"gamma={gphi:10.5g} | {row['status']:11s} | "
                    f"trap diff={row['trap_abs_diff']:.2e} | "
                    f"loss diff={row['loss_abs_diff']:.2e} | "
                    f"legacy active={row['legacy_active_residual']:.2e} | "
                    f"new balance={row['integrated_balance_error']:.2e} | "
                    f"legacy tmax={row['legacy_tmax']:.3g}"
                )

    passed = sum(row.get("status") == "PASS" for row in rows)
    failed = sum(row.get("status") == "FAIL" for row in rows)
    inconclusive = sum(row.get("status") == "INCONCLUSIVE" for row in rows)
    errors = sum(row.get("status") == "ERROR" for row in rows)

    print("\n" + "=" * 112)
    print(f"PASS: {passed} | FAIL: {failed} | INCONCLUSIVE: {inconclusive} | ERROR: {errors} | TOTAL: {len(rows)}")

    if csv_path is not None:
        fieldnames = sorted({key for row in rows for key in row.keys()})
        with csv_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
        print(f"CSV report: {csv_path}")

    print("=" * 112)

    if failed or errors:
        return 1
    if inconclusive:
        return 2
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Validate the integrated transient-Liouvillian ENAQT method."
    )
    parser.add_argument(
        "--full-grid",
        action="store_true",
        help="also test all 22 ENAQT sweep points for each of the six configurations",
    )
    parser.add_argument(
        "--csv",
        default="enaqt_validation_results.csv",
        help="CSV output filename (default: enaqt_validation_results.csv)",
    )
    args = parser.parse_args()

    return run_validation(
        full_grid=args.full_grid,
        csv_path=Path(args.csv).resolve() if args.csv else None,
    )


if __name__ == "__main__":
    raise SystemExit(main())
