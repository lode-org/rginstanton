#!/usr/bin/env python3
"""Render docs/source/_static/goswami-thermal-tiers.svg and .png from measured
output of `cargo run --release --example goswami_dynamic`."""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

PALETTE = {
    "eckart": "#1b6ca8",
    "g12": "#2b7a5b",
    "g6": "#c25e1a",
    "static": "#7a6f66",
    "grid": "#e2ddd5",
    "ink": "#221f1c",
}


def main() -> None:
    if len(sys.argv) < 3:
        raise SystemExit("Usage: make_goswami_figure.py <rginstanton_goswami.tsv> <out_dir>")
    tsv_path = Path(sys.argv[1])
    out_dir = Path(sys.argv[2])
    out_dir.mkdir(parents=True, exist_ok=True)

    with tsv_path.open(newline="") as fh:
        rows = list(csv.DictReader(fh, delimiter="\t"))

    series = {}
    for r in rows:
        key = (r["barrier"], float(r["alpha"]))
        series.setdefault(key, []).append(r)

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.8,
            "axes.edgecolor": PALETTE["ink"],
            "axes.labelcolor": PALETTE["ink"],
            "xtick.color": PALETTE["ink"],
            "ytick.color": PALETTE["ink"],
            "axes.facecolor": "#fbf9f5",
            "figure.facecolor": "#ffffff",
        }
    )

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 4.2), dpi=150)

    specs = [
        (("eckart_sym", 12.0), r"Eckart ($\alpha=12$)", PALETTE["eckart"], "o"),
        (("gaussian", 12.0), r"Gaussian ($\alpha=12$)", PALETTE["g12"], "s"),
        (("gaussian", 6.0), r"Gaussian ($\alpha=6$)", PALETTE["g6"], "^"),
    ]

    for key, label, color, marker in specs:
        pts = sorted(series.get(key, []), key=lambda x: float(x["rho"]))
        if not pts:
            continue
        rho = [float(p["rho"]) for p in pts]
        d_static = [float(p["ln_flux_static"]) - float(p["ln_flux_kemble"]) for p in pts]
        d_dyn = [float(p["ln_flux_dyn"]) - float(p["ln_flux_kemble"]) for p in pts]
        k_hat = [float(p["k_hat"]) for p in pts]

        ax1.plot(rho, d_static, linestyle="--", color=color, alpha=0.55, marker=marker, markersize=5, label=f"{label} static $W_2$")
        ax1.plot(rho, d_dyn, linestyle="-", color=color, linewidth=2.1, marker=marker, markersize=6, label=f"{label} dynamic $W_2^{{\\mathrm{{dyn}}}}$")
        ax2.plot(rho, k_hat, linestyle="-", color=color, linewidth=1.9, marker=marker, markersize=6, label=label)

    ax1.axhline(0.0, color=PALETTE["ink"], linewidth=0.8, alpha=0.5)
    ax1.set_xlabel(r"Reduced inverse temperature $\rho = \beta / \beta_c$")
    ax1.set_ylabel(r"$\ln(\kappa / \kappa_{\mathrm{Kemble}})$")
    ax1.set_title(r"(a) Conformal/drift $W_2^{\mathrm{dyn}}$ vs static $W_2$")
    ax1.grid(color=PALETTE["grid"], linewidth=0.7)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(frameon=True, facecolor="#ffffff", edgecolor=PALETTE["grid"], fontsize=7.6, loc="upper left")

    ax2.axhspan(-2.0, 0.7, color="#e9f5ee", alpha=0.45, zorder=0)
    ax2.axhline(0.7, color="#c0392b", linestyle="--", linewidth=1.2, label=r"PSIS gate $\hat{k}=0.7$")
    ax2.axhline(0.0, color=PALETTE["ink"], linewidth=0.7, alpha=0.4)
    ax2.set_xlabel(r"Reduced inverse temperature $\rho = \beta / \beta_c$")
    ax2.set_ylabel(r"PSIS tail shape $\hat{k}$ (via rgmin::laplace_quad)")
    ax2.set_title(r"(b) Self-diagnosing PSIS $\hat{k}$ across barriers")
    ax2.set_ylim(-1.95, 2.05)
    ax2.grid(color=PALETTE["grid"], linewidth=0.7)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(frameon=True, facecolor="#ffffff", edgecolor=PALETTE["grid"], fontsize=8.4, loc="upper right")

    fig.tight_layout()
    svg_path = out_dir / "goswami-thermal-tiers.svg"
    png_path = out_dir / "goswami-thermal-tiers.png"
    fig.savefig(svg_path, bbox_inches="tight")
    fig.savefig(png_path, dpi=150, bbox_inches="tight")
    print(f"wrote {svg_path} and {png_path}")


if __name__ == "__main__":
    main()
