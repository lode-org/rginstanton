"""Demonstrate decoupled support-subset Hessian rates with rginstanton.lineb_rate_from_hessians.

Uses an analytic 3D Eckart barrier with x-dependent transverse frequencies so the
curvature varies smoothly across the turning interval, then compares full 11-image
Hessians against endpoint- and barrier-spanning support subsets.

    python examples/support_subset_hessians.py --tsv docs/data/support_subset_hessians.tsv
"""

from __future__ import annotations

import argparse
import csv
import math
import sys
from pathlib import Path

import numpy as np
from rginstanton import lineb_rate_from_hessians, lineb_solve


def anharmonic_bath_surface(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """V(x, y, z) = sech^2(x) + 0.5*(1 + 0.35*sech^2(x))*y^2 + 0.5*(2.2 - 0.4*tanh(x))*z^2."""
    pts = np.ascontiguousarray(x, dtype=np.float64).reshape(-1, 3)
    e = np.empty(len(pts), dtype=np.float64)
    g = np.empty_like(pts)
    for i in range(len(pts)):
        x0, y0, z0 = pts[i, 0], pts[i, 1], pts[i, 2]
        s = 1.0 / math.cosh(x0)
        s2 = s * s
        t = math.tanh(x0)
        ds2 = -2.0 * s2 * t
        ky = 1.0 + 0.35 * s2
        kz = 2.2 - 0.40 * t
        e[i] = s2 + 0.5 * ky * y0 * y0 + 0.5 * kz * z0 * z0
        g[i, 0] = ds2 + 0.5 * (0.35 * ds2) * y0 * y0 + 0.5 * (-0.40 * s2) * z0 * z0
        g[i, 1] = ky * y0
        g[i, 2] = kz * z0
    return e, g


def analytic_hessian(pos: np.ndarray) -> np.ndarray:
    """Exact 3x3 Cartesian Hessian along y = z = 0."""
    x0 = float(pos[0])
    s = 1.0 / math.cosh(x0)
    s2 = s * s
    t = math.tanh(x0)
    h = np.zeros((3, 3), dtype=np.float64)
    h[0, 0] = 4.0 * s2 * t * t - 2.0 * s2 * s2
    h[1, 1] = 1.0 + 0.35 * s2
    h[2, 2] = 2.2 - 0.40 * t
    return h


def run_ablation(energies: list[float], n_images: int = 11, beads: int = 64) -> list[dict[str, object]]:
    masses = np.array([1.0], dtype=np.float64)
    subsets: list[tuple[str, list[int]]] = [
        ("full_11", list(range(n_images))),
        ("turn_neighbors_9", [0, 1, 2, 4, 5, 6, 8, 9, 10]),
        ("turn_neighbors_7", [0, 1, 3, 5, 7, 9, 10]),
        ("even_stride_6", [0, 2, 4, 6, 8, 10]),
        ("coarse_5", [0, 2, 5, 8, 10]),
        ("no_turn_neighbors_5", [0, 3, 5, 7, 10]),
    ]

    rows: list[dict[str, object]] = []
    for energy in energies:
        turn = math.acosh(1.0 / math.sqrt(energy))
        seed = np.zeros((n_images, 3), dtype=np.float64)
        seed[:, 0] = np.linspace(-1.05 * turn, 1.05 * turn, n_images)
        band = lineb_solve(
            anharmonic_bath_surface,
            seed,
            masses,
            energy,
            1e-6,
            1e-6,
            max_steps=600,
            beads=0,
            endpoint_kappa=0.2,
            linear_seed=True,
            endpoint_convergence=True,
            batch_surface=True,
        )
        opt_pos = np.asarray(band.positions, dtype=np.float64)
        full_h = np.stack([analytic_hessian(opt_pos[i]) for i in range(n_images)], axis=0)

        ref_log_rate: float | None = None
        for name, supports in subsets:
            try:
                res = lineb_rate_from_hessians(
                    anharmonic_bath_surface,
                    opt_pos,
                    masses,
                    energy,
                    beads,
                    full_h[supports],
                    support_indices=supports,
                    batch_surface=True,
                )
            except RuntimeError as error:
                # Too few supports can lose the one direction down.
                print(f"no rate for {name} at E = {energy:.2f}: {error}", file=sys.stderr)
                continue
            if ref_log_rate is None:
                ref_log_rate = float(res.log_rate_over_reactant)
            rel_err_pct = (math.exp(float(res.log_rate_over_reactant) - ref_log_rate) - 1.0) * 100.0
            rows.append(
                {
                    "energy": f"{energy:.2f}",
                    "subset": name,
                    "n_supports": len(supports),
                    "supports": ",".join(str(i) for i in supports),
                    "hessian_grad_cost_per_dof": 2 * len(supports),
                    "log_rate_over_reactant": f"{res.log_rate_over_reactant:.8f}",
                    "rel_rate_err_pct": f"{rel_err_pct:.6f}",
                    "abs_rel_rate_err_pct": f"{abs(rel_err_pct):.6f}",
                    "negative_modes": int(res.negative_modes),
                    "modes": int(res.modes),
                }
            )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tsv", type=Path, help="Optional TSV output path")
    args = parser.parse_args()

    rows = run_ablation([0.15, 0.25, 0.40, 0.55])
    fields = [
        "energy",
        "subset",
        "n_supports",
        "supports",
        "hessian_grad_cost_per_dof",
        "log_rate_over_reactant",
        "rel_rate_err_pct",
        "abs_rel_rate_err_pct",
        "negative_modes",
        "modes",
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
