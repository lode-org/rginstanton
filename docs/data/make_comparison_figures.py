# /// script
# requires-python = ">=3.11"
# dependencies = ["matplotlib==3.10.*"]
# ///
"""Draw the ammonia-borane comparison figures for the theory page.

    uv run --script docs/data/make_comparison_figures.py

Reads the CSV files beside this script and writes SVG files to
docs/source/_static/. The rate file holds the LI-NEB rate over the i-PI rate at
the i-PI temperatures; the DL-FIND file holds the LI-NEB rate over the
DL-FIND rate and the gradient counts of each DL-FIND run; the cost file
holds the gradient evaluations of the path search and of the rate for one
temperature.
"""
from __future__ import annotations

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent
STATIC = HERE.parent / "source" / "_static"
SERIES = ("#257de0", "#f47230", "#7d56c2")
TEXT = "#191919"
MUTED = "#666666"
GRID = "#e7e7e7"

plt.rcParams.update({
    "font.size": 10,
    "axes.edgecolor": MUTED,
    "axes.labelcolor": TEXT,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "svg.fonttype": "none",
    "svg.hashsalt": "rginstanton",
})


def dlfind_rows(beads: int) -> list[dict[str, str]]:
    rows = csv.DictReader((HERE / "ammonia-borane-dlfind.csv").open())
    return [r for r in rows if int(r["beads"]) == beads]


def rates() -> None:
    rows = list(csv.DictReader((HERE / "ammonia-borane-rates.csv").open()))
    dl = dlfind_rows(64)
    t = [float(r["temperature_K"]) for r in rows]
    series = (
        ("i-PI, 64 beads", [100 * (float(r["li_over_ipi64"]) - 1) for r in rows]),
        ("i-PI, 32/64 extrapolation", [100 * (float(r["li_over_ipi_extrapolated"]) - 1) for r in rows]),
    )
    fig, ax = plt.subplots(figsize=(6.4, 3.4), layout="constrained")
    ax.axhline(0, color=MUTED, linewidth=1)
    for (label, y), color in zip(series, SERIES):
        ax.plot(t, y, color=color, linewidth=2, marker="o", markersize=5,
                markeredgecolor="white", markeredgewidth=1, label=label)
        ax.annotate(label, (t[-1], y[-1]), xytext=(6, 0), textcoords="offset points",
                    va="center", color=TEXT, fontsize=9)
    dt = [float(r["temperature_K"]) for r in dl]
    dy = [100 * (float(r["li_over_dlfind"]) - 1) for r in dl]
    ax.plot(dt, dy, linestyle="none", color=SERIES[2], marker="D", markersize=7,
            markeredgecolor="white", markeredgewidth=1, label="DL-FIND, 64 beads")
    for x, v in zip(dt, dy):
        ax.annotate(f"DL-FIND {v:+.1f}%", (x, v), xytext=(8, -10 if v < 0 else 8),
                    textcoords="offset points", color=TEXT, fontsize=9)
    ax.set_xlabel("Temperature (K)")
    ax.set_ylabel("LI-NEB rate above reference (%)")
    ax.set_xlim(min(t + dt) - 3, max(t + dt) + 40)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(STATIC / "borane-rate-agreement.svg", metadata={"Date": None})
    plt.close(fig)


def costs() -> None:
    rows = list(csv.DictReader((HERE / "ammonia-borane-costs.csv").open()))
    for r in dlfind_rows(64):
        rows.append({"method": f"DL-FIND, 64 beads, {float(r['temperature_K']):.1f} K",
                     "search_gradients": r["search_gradients"], "rate_gradients": r["rate_gradients"]})
    names = [r["method"] for r in rows][::-1]
    search = [int(r["search_gradients"]) if r["search_gradients"] else 0 for r in rows][::-1]
    rate = [int(r["rate_gradients"]) for r in rows][::-1]
    fig, ax = plt.subplots(figsize=(6.4, 3.4), layout="constrained")
    y = range(len(names))
    ax.barh(y, search, height=0.55, color=SERIES[0], edgecolor="white", linewidth=2,
            label="path search")
    ax.barh(y, rate, left=search, height=0.55, color=SERIES[1], edgecolor="white",
            linewidth=2, label="rate (ring Hessian, bead gradients)")
    for i, (s, r, row) in enumerate(zip(search, rate, rows[::-1])):
        note = f"{s + r:,}" if row["search_gradients"] else f"{r:,} + search"
        ax.annotate(note, (s + r, i), xytext=(6, 0), textcoords="offset points",
                    va="center", color=TEXT, fontsize=9)
    ax.set_yticks(list(y), names)
    ax.set_xlabel("Gradient evaluations for one temperature")
    ax.set_xlim(0, max(s + r for s, r in zip(search, rate)) * 1.32)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    fig.legend(loc="outside upper center", ncol=2, frameon=False, fontsize=9)
    fig.savefig(STATIC / "borane-gradient-cost.svg", metadata={"Date": None})
    plt.close(fig)


if __name__ == "__main__":
    rates()
    costs()
