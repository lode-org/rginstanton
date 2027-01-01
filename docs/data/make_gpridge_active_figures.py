#!/usr/bin/env python3
"""Render docs/source/_static/gpridge-active-lineb.{svg,png} and
docs/source/_static/support-subset-hessians.{svg,png} from measured TSV benchmarks."""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

PALETTE = {
    "indigo": "#1b6ca8",
    "teal": "#2b7a5b",
    "amber": "#c25e1a",
    "slate": "#7a6f66",
    "crimson": "#b83b3b",
    "grid": "#e2ddd5",
    "ink": "#221f1c",
    "bg": "#fbf9f5",
}


def setup_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.8,
            "axes.edgecolor": PALETTE["ink"],
            "axes.labelcolor": PALETTE["ink"],
            "xtick.color": PALETTE["ink"],
            "ytick.color": PALETTE["ink"],
            "axes.facecolor": PALETTE["bg"],
            "figure.facecolor": "#ffffff",
        }
    )


def plot_active_learning(tsv_path: Path, out_dir: Path) -> None:
    with tsv_path.open(newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh, delimiter="\t"))

    energies = sorted({float(r["energy"]) for r in rows})
    by_solver: dict[str, dict[float, dict[str, str]]] = {}
    for r in rows:
        by_solver.setdefault(r["solver"], {})[float(r["energy"])] = r

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.3), dpi=150)

    x = np.arange(len(energies))
    width = 0.26
    specs = [
        ("fire2_physical", "Physical FIRE2", PALETTE["slate"], -width),
        ("gpridge_default_noise", r"GPRidge ($\sigma^2=10^{-4}$)", PALETTE["amber"], 0.0),
        ("gpridge_tight_noise", r"GPRidge tight ($\sigma^2=10^{-10}$)", PALETTE["teal"], width),
    ]

    for key, label, color, offset in specs:
        vals = [int(by_solver[key][e]["physical_opt_calls"]) for e in energies]
        bars = ax1.bar(x + offset, vals, width=width * 0.92, color=color, label=label, zorder=3)
        for b, v in zip(bars, vals):
            ax1.text(
                b.get_x() + b.get_width() / 2.0,
                v + max(vals) * 0.015,
                str(v),
                ha="center",
                va="bottom",
                fontsize=7.6,
                color=PALETTE["ink"],
            )

    ax1.set_xticks(x)
    ax1.set_xticklabels([f"{e:.2f}" for e in energies])
    ax1.set_ylim(0, max(int(by_solver["fire2_physical"][e]["physical_opt_calls"]) for e in energies) * 1.24)
    ax1.set_xlabel(r"Target tunneling energy $E / V^\ddagger$")
    ax1.set_ylabel("Physical optimizer gradient calls")
    ax1.set_title("(a) Physical gradient budget across target energies")
    ax1.grid(axis="y", color=PALETTE["grid"], linewidth=0.7, zorder=0)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(frameon=True, facecolor="#ffffff", edgecolor=PALETTE["grid"], fontsize=8.0, loc="upper left")

    fire_calls = [int(by_solver["fire2_physical"][e]["physical_opt_calls"]) for e in energies]
    for key, label, color, marker in [
        ("gpridge_default_noise", r"GPRidge ($\sigma^2=10^{-4}$)", PALETTE["amber"], "s"),
        ("gpridge_tight_noise", r"GPRidge tight ($\sigma^2=10^{-10}$)", PALETTE["teal"], "o"),
    ]:
        speedup = [
            f / max(1, int(by_solver[key][e]["physical_opt_calls"]))
            for f, e in zip(fire_calls, energies)
        ]
        ax2.plot(
            energies,
            speedup,
            color=color,
            marker=marker,
            linewidth=2.1,
            markersize=6.5,
            label=label,
        )

    ax2.axhline(1.0, color=PALETTE["slate"], linestyle="--", linewidth=1.1, label="Parity with FIRE2")
    ax2.set_xlabel(r"Target tunneling energy $E / V^\ddagger$")
    ax2.set_ylabel("Physical call reduction factor (FIRE2 / GPRidge)")
    ax2.set_title("(b) Gradient-call speedup from tight noise variance")
    ax2.grid(color=PALETTE["grid"], linewidth=0.7)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(frameon=True, facecolor="#ffffff", edgecolor=PALETTE["grid"], fontsize=8.2, loc="best")

    fig.tight_layout()
    for ext in ("svg", "png"):
        out = out_dir / f"gpridge-active-lineb.{ext}"
        fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {out_dir / 'gpridge-active-lineb.svg'} and .png")


def plot_support_hessians(tsv_path: Path, out_dir: Path) -> None:
    with tsv_path.open(newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh, delimiter="\t"))

    energies = sorted({float(r["energy"]) for r in rows})
    by_sub: dict[str, dict[float, dict[str, str]]] = {}
    for r in rows:
        by_sub.setdefault(r["subset"], {})[float(r["energy"])] = r

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.3), dpi=150)

    specs = [
        ("turn_neighbors_9", "9 supports (turning neighbors)", PALETTE["teal"], "o"),
        ("turn_neighbors_7", "7 supports (turning neighbors)", PALETTE["indigo"], "s"),
        ("even_stride_6", "6 supports (even stride)", PALETTE["amber"], "^"),
        ("coarse_5", "5 supports (coarse)", PALETTE["slate"], "D"),
        ("no_turn_neighbors_5", "5 supports (no turning neighbors)", PALETTE["crimson"], "v"),
    ]

    for key, label, color, marker in specs:
        # A subset has no row where its ring gave no rate.
        measured = sorted(by_sub[key])
        errs = [float(by_sub[key][e]["abs_rel_rate_err_pct"]) for e in measured]
        ax1.plot(measured, errs, color=color, marker=marker, linewidth=2.0, markersize=6, label=label)

    ax1.axhline(0.5, color=PALETTE["ink"], linestyle="--", linewidth=1.0, alpha=0.6, label="0.5% accuracy threshold")
    ax1.set_yscale("log")
    ax1.set_ylim(1e-3, 180.0)
    ax1.set_xlabel(r"Target tunneling energy $E / V^\ddagger$")
    ax1.set_ylabel(r"Relative rate error $|k_{\mathrm{sub}}/k_{\mathrm{full}} - 1|$ (%)")
    ax1.set_title("(a) Rate accuracy vs. support placement (64 beads)")
    ax1.grid(color=PALETTE["grid"], linewidth=0.7, which="major")
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(frameon=True, facecolor="#ffffff", edgecolor=PALETTE["grid"], fontsize=7.4, loc="lower left")

    order = [
        ("full_11", "Full 11", PALETTE["ink"]),
        ("turn_neighbors_9", "9 (turn nbrs)", PALETTE["teal"]),
        ("turn_neighbors_7", "7 (turn nbrs)", PALETTE["indigo"]),
        ("even_stride_6", "6 (even)", PALETTE["amber"]),
        ("coarse_5", "5 (coarse)", PALETTE["slate"]),
        ("no_turn_neighbors_5", "5 (no nbrs)", PALETTE["crimson"]),
    ]
    rows_of = [list(by_sub[k].values()) for k, _, _ in order]
    costs = [int(r[0]["hessian_grad_cost_per_dof"]) for r in rows_of]
    max_errs = [max(float(row["abs_rel_rate_err_pct"]) for row in r) for r in rows_of]
    labels = [lbl for _, lbl, _ in order]
    colors = [c for _, _, c in order]

    y = np.arange(len(order))
    bars = ax2.barh(y, costs, color=colors, height=0.62, zorder=3)
    for b, c, err in zip(bars, costs, max_errs):
        note = "exact ref" if err == 0.0 else f"max err {err:.2f}%"
        ax2.text(
            c + 0.35,
            b.get_y() + b.get_height() / 2.0,
            f"{c}D ({note})",
            va="center",
            ha="left",
            fontsize=8.2,
            color=PALETTE["ink"],
        )

    ax2.set_yticks(y)
    ax2.set_yticklabels(labels)
    ax2.invert_yaxis()
    ax2.set_xlim(0, max(costs) * 1.48)
    ax2.set_xlabel("Curvature gradient calls per Cartesian DOF (2 × supports)")
    ax2.set_title("(b) Curvature cost vs. worst-case rate error")
    ax2.grid(axis="x", color=PALETTE["grid"], linewidth=0.7, zorder=0)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    fig.tight_layout()
    for ext in ("svg", "png"):
        out = out_dir / f"support-subset-hessians.{ext}"
        fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {out_dir / 'support-subset-hessians.svg'} and .png")


def main() -> None:
    if len(sys.argv) < 4:
        raise SystemExit(
            "Usage: make_gpridge_active_figures.py <active.tsv> <subset.tsv> <out_dir>"
        )
    setup_style()
    out_dir = Path(sys.argv[3])
    out_dir.mkdir(parents=True, exist_ok=True)
    plot_active_learning(Path(sys.argv[1]), out_dir)
    plot_support_hessians(Path(sys.argv[2]), out_dir)


if __name__ == "__main__":
    main()
