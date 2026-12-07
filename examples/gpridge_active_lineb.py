"""Compare physical FIRE2 against TheochemUI/gpridge active-learning LI-NEB on an
analytic coupled Eckart barrier embedded in a fixed reference frame.

Run with a gpridge-enabled rginstanton wheel:

    python examples/gpridge_active_lineb.py --tsv docs/data/gpridge_active_benchmark.tsv
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np
from rginstanton import lineb_solve


# Fixed reference coordinates supplying pair descriptors for the atomic GP model.
FROZEN_Z = [6, 6, 6, 6]
FROZEN_POS = [
    -2.2, 0.0, 0.0,
    2.2, 0.0, 0.0,
    0.0, 2.0, 0.0,
    0.0, -2.0, 0.0,
]


def coupled_eckart_barrier(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """One-atom 3D coupled barrier: V(x,y,z) = sech^2(x) + 0.5*ky(x)*y^2 + 0.5*kz(x)*z^2."""
    pts = np.ascontiguousarray(x, dtype=np.float64).reshape(-1, 3)
    e = np.empty(len(pts), dtype=np.float64)
    g = np.empty_like(pts)
    for i in range(len(pts)):
        x0, y0, z0 = pts[i, 0], pts[i, 1], pts[i, 2]
        sech = 1.0 / math.cosh(x0)
        sech2 = sech * sech
        tanh = math.tanh(x0)
        # Mild anharmonic x-y coupling bends the optimal tunneling path off the x-axis.
        y_shift = y0 - 0.18 * sech2
        ky = 1.5 + 0.30 * sech2
        kz = 2.0 - 0.25 * tanh
        dsech2 = -2.0 * sech2 * tanh
        e[i] = sech2 + 0.5 * ky * y_shift * y_shift + 0.5 * kz * z0 * z0
        g[i, 0] = (
            dsech2
            + 0.5 * (0.30 * dsech2) * y_shift * y_shift
            + ky * y_shift * (-0.18 * dsech2)
            + 0.5 * (-0.25 * sech2) * z0 * z0
        )
        g[i, 1] = ky * y_shift
        g[i, 2] = kz * z0
    return e, g


def initial_seed(energy: float, n_images: int = 11) -> np.ndarray:
    """Slightly perturbed straight-line seed across the barrier at target energy."""
    turn = math.acosh(1.0 / math.sqrt(energy))
    xs = np.linspace(-1.05 * turn, 1.05 * turn, n_images)
    seed = np.zeros((n_images, 3), dtype=np.float64)
    seed[:, 0] = xs
    # Deliberate transverse offset so the optimizer must relax corner-cutting curvature.
    seed[:, 1] = 0.08 * np.exp(-0.5 * xs * xs)
    seed[:, 2] = 0.03 * np.sin(xs)
    return seed


def run_benchmark(energies: list[float], tol: float = 1e-4) -> list[dict[str, object]]:
    masses = np.array([1.0], dtype=np.float64)
    rows: list[dict[str, object]] = []

    configs: list[tuple[str, dict[str, object] | None]] = [
        ("fire2_physical", None),
        (
            "gpridge_default_noise",
            {
                "lineb.searchModel": "gpridge",
                "surrogateGp.covarianceNoiseVariance": 1e-4,
                "surrogateGp.jitterVariance": 1e-6,
                "gpridge.bandExtensions.maxInnerIterations": 1200,
                "gpridge.bandExtensions.maxOuterIterations": 8,
                "gpridge.bandExtensions.acquisitionBatch": 4,
                "gpridge.bandExtensions.localWindow": 48,
                "gpridge.bandExtensions.judgedAppendSigmas": 2.0,
                "gpridge.bandExtensions.trustRadius": 0.40,
                "gpridge.bandExtensions.activeFrozenRadius": 5.5,
            },
        ),
        (
            "gpridge_tight_noise",
            {
                "lineb.searchModel": "gpridge",
                "surrogateGp.covarianceNoiseVariance": 1e-10,
                "surrogateGp.jitterVariance": 1e-12,
                "gpridge.bandExtensions.maxInnerIterations": 1500,
                "gpridge.bandExtensions.maxOuterIterations": 8,
                "gpridge.bandExtensions.acquisitionBatch": 4,
                "gpridge.bandExtensions.localWindow": 48,
                "gpridge.bandExtensions.judgedAppendSigmas": 2.0,
                "gpridge.bandExtensions.trustRadius": 0.40,
                "gpridge.bandExtensions.activeFrozenRadius": 5.5,
            },
        ),
    ]

    for energy in energies:
        seed = initial_seed(energy)
        for label, fields in configs:
            kwargs: dict[str, object] = {
                "max_steps": 800,
                "beads": 0,
                "method": "fire2",
                "endpoint_kappa": 0.2,
                "linear_seed": True,
                "endpoint_convergence": True,
                "batch_surface": True,
            }
            if fields is not None:
                kwargs.update(
                    {
                        "resolved_fields_json": json.dumps(fields),
                        "atomic_numbers": [1],
                        "frozen_atomic_numbers": FROZEN_Z,
                        "frozen_positions": FROZEN_POS,
                    }
                )
            res = lineb_solve(
                coupled_eckart_barrier, seed, masses, energy, tol, tol, **kwargs
            )
            sc = getattr(res, "search_counts", {}) or {}
            rows.append(
                {
                    "energy": f"{energy:.2f}",
                    "solver": label,
                    "physical_opt_calls": int(res.surface_calls["optimization"]),
                    "physical_total_calls": int(res.surface_calls["total"]),
                    "gp_fits": int(sc.get("model_fits", 0)),
                    "gp_predictions": int(sc.get("model_predictions", 0)),
                    "accepted_bands": int(sc.get("accepted_bands", 0)),
                    "iterations": int(res.iterations),
                    "action": f"{res.action:.8f}",
                    "temperature": f"{res.temperature:.8f}",
                }
            )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tsv", type=Path, help="Optional TSV output path")
    args = parser.parse_args()

    energies = [0.20, 0.30, 0.40, 0.50, 0.60]
    rows = run_benchmark(energies)

    fields = [
        "energy",
        "solver",
        "physical_opt_calls",
        "physical_total_calls",
        "gp_fits",
        "gp_predictions",
        "accepted_bands",
        "iterations",
        "action",
        "temperature",
    ]
    if args.tsv:
        args.tsv.parent.mkdir(parents=True, exist_ok=True)
        with args.tsv.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=fields, delimiter="\t")
            writer.writeheader()
            writer.writerows(rows)
        print(f"wrote {args.tsv} ({len(rows)} rows)")
    else:
        print("\t".join(fields))
        for r in rows:
            print("\t".join(str(r[k]) for k in fields))


if __name__ == "__main__":
    main()
