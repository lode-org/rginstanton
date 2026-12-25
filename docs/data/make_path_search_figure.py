# /// script
# requires-python = ">=3.11"
# dependencies = ["matplotlib==3.10.*", "numpy>=1.24", "scipy>=1.11"]
# ///
"""Draw the path-search figure for the theory page.

    uv run --script docs/data/make_path_search_figure.py

The surface is a two-dimensional model with one unit mass on each
coordinate, a curved valley of radius R and a barrier across it:

    V(r, theta) = K (r - R)^2 / 2 + V0 ((theta / theta0)^2 - 1)^2

with theta measured from the +y axis. At the fixed energy E the script
compares three paths between the two sides of the contour V = E:

- the minimum-energy path, the arc r = R between its turning points;
- the straight line between those same two turning points;
- the minimum-action path, found by minimizing the trapezoid action
  sum (sigma_j + sigma_{j+1}) |q_{j+1} - q_j| / 2, sigma = sqrt(2 (V - E)),
  over the image radii, with each end free to slide along V = E.

It prints the abbreviated action W of each path, evaluated by the same
trapezoid on 401 points, and writes docs/source/_static/path-search-contour.svg.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy.interpolate import CubicSpline  # noqa: E402
from scipy.optimize import minimize  # noqa: E402

HERE = Path(__file__).resolve().parent
STATIC = HERE.parent / "source" / "_static"
TEXT = "#191919"
MUTED = "#666666"
SERIES = {"mep": "#666666", "line": "#257de0", "map": "#f47230"}

R, K, V0, THETA0, E = 1.0, 12.0, 1.0, 1.1, 0.25
IMAGES = 41
SAMPLES = 401

plt.rcParams.update({
    "font.size": 10,
    "axes.edgecolor": MUTED,
    "axes.labelcolor": TEXT,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "svg.fonttype": "none",
    "svg.hashsalt": "rginstanton",
})


def potential(x, y):
    r = np.hypot(x, y)
    theta = np.arctan2(x, y)
    return 0.5 * K * (r - R) ** 2 + V0 * ((theta / THETA0) ** 2 - 1) ** 2


def action(path: np.ndarray) -> float:
    sigma = np.sqrt(np.maximum(2 * (potential(path[:, 0], path[:, 1]) - E), 0.0))
    lengths = np.linalg.norm(np.diff(path, axis=0), axis=1)
    return float(np.sum(0.5 * (sigma[1:] + sigma[:-1]) * lengths))


def turning_angle(radius: float) -> float:
    """Angle on the inner side of the barrier where V(radius, angle) = E."""
    left = E - 0.5 * K * (radius - R) ** 2
    return THETA0 * np.sqrt(1 - np.sqrt(max(left, 1e-15) / V0))


def polar(radii: np.ndarray, end_radius: float) -> np.ndarray:
    end = turning_angle(end_radius)
    theta = np.linspace(-end, end, len(radii))
    return np.c_[radii * np.sin(theta), radii * np.cos(theta)]


def minimum_action_path() -> np.ndarray:
    def band(z):
        return polar(np.r_[z[0], z[1:], z[0]], z[0])

    def objective(z):
        path = band(z)
        if (potential(path[1:-1, 0], path[1:-1, 1]) <= E).any():
            return 1e3
        return action(path)

    reach = np.sqrt(2 * E / K)
    start = np.full(IMAGES - 1, R)
    bounds = [(R - reach + 1e-6, R + reach - 1e-6)] + [(0.3, 1.5)] * (IMAGES - 2)
    result = minimize(objective, start, method="L-BFGS-B", bounds=bounds,
                      options={"maxiter": 20000})
    if not result.success:
        raise RuntimeError(result.message)
    coarse = band(result.x)
    # Resample the converged band on the same number of points as the others.
    arc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(coarse, axis=0), axis=1))]
    spline = CubicSpline(arc / arc[-1], coarse)
    return spline(np.linspace(0, 1, SAMPLES))


def main() -> None:
    end = turning_angle(R)
    theta = np.linspace(-end, end, SAMPLES)
    mep = np.c_[R * np.sin(theta), R * np.cos(theta)]
    line = np.linspace(mep[0], mep[-1], SAMPLES)
    best = minimum_action_path()
    paths = (
        ("mep", "minimum-energy path", mep, "-"),
        ("line", "straight line", line, "--"),
        ("map", "minimum-action path", best, "-"),
    )
    for key, label, path, _ in paths:
        print(f"{label}: W = {action(path):.4f}")

    fig, ax = plt.subplots(figsize=(6.4, 4.4), layout="constrained")
    x, y = np.meshgrid(np.linspace(-1.25, 1.25, 400), np.linspace(0.1, 1.3, 280))
    v = potential(x, y)
    levels = np.linspace(0.0, 2.0, 11)
    ax.contourf(x, y, v, levels=levels, cmap="Greys", alpha=0.35, extend="max")
    ax.contour(x, y, v, levels=levels, colors=MUTED, linewidths=0.4)
    ax.contour(x, y, v, levels=[E], colors=TEXT, linewidths=1.6)
    for key, label, path, style in paths:
        ax.plot(path[:, 0], path[:, 1], style, color=SERIES[key], linewidth=2.2,
                label=f"{label}, W = {action(path):.3f}")
    ax.plot(best[[0, -1], 0], best[[0, -1], 1], "o", color=SERIES["map"],
            markeredgecolor="white", markersize=7)
    ax.plot(mep[[0, -1], 0], mep[[0, -1], 1], "o", color=SERIES["mep"],
            markeredgecolor="white", markersize=7)
    ax.annotate("V = E", (-1.08, 0.8), ha="center", color=TEXT, fontsize=9)
    ax.annotate("saddle", (0.0, 1.0), xytext=(6, -12), textcoords="offset points",
                color=TEXT, fontsize=9)
    ax.plot([0.0], [1.0], "x", color=TEXT, markersize=6)
    ax.set_aspect("equal")
    ax.set_xlabel("x (model length units)")
    ax.set_ylabel("y (model length units)")
    fig.legend(loc="outside lower center", ncol=1, frameon=False, fontsize=9)
    fig.savefig(STATIC / "path-search-contour.svg", metadata={"Date": None})
    plt.close(fig)


if __name__ == "__main__":
    main()
