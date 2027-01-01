"""Fixed-energy LI-NEB through the nanobind wrapper."""

from __future__ import annotations

import math
import warnings
import zlib
from functools import partial

import numpy as np
import pytest

from rginstanton import LinebResult, lineb_rate_from_hessians, lineb_solve


def eckart(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """One-atom Eckart barrier V = sech^2(x) on the first Cartesian coordinate."""
    row = np.ascontiguousarray(x, dtype=np.float64).reshape(1, -1)
    coord = row[0, 0]
    s = 1.0 / math.cosh(coord)
    energy = np.array([s * s], dtype=np.float64)
    gradient = np.zeros((1, row.shape[1]), dtype=np.float64)
    gradient[0, 0] = -2.0 * s * s * math.tanh(coord)
    return energy, gradient


def eckart_seed(n_images: int = 9) -> tuple[np.ndarray, float, float]:
    energy = 0.25
    turning = math.acosh(math.sqrt(1.0 / energy))
    end = 0.5 * turning
    xs = np.linspace(-end, end, n_images, dtype=np.float64)
    positions = np.zeros((n_images, 3), dtype=np.float64)
    positions[:, 0] = xs
    spacing = turning * 2.0 / (n_images - 1)
    panels = 8.0
    endpoint_scale = 0.2
    tol = endpoint_scale * spacing / (8.0 * panels**4)
    return positions, energy, tol


def test_lineb_solve_path_only_returns_nan_rate() -> None:
    positions, energy, tol = eckart_seed()
    masses = np.array([1.0], dtype=np.float64)
    result = lineb_solve(
        eckart,
        positions,
        masses,
        energy,
        tol,
        tol,
        molecular=False,
        max_steps=500,
        beads=0,
    )
    assert isinstance(result, LinebResult)
    optimized = np.asarray(result.positions, dtype=np.float64)
    assert optimized.shape == positions.shape
    assert math.isfinite(result.action)
    assert math.isfinite(result.half_period)
    assert math.isfinite(result.half_period_dynamics)
    assert math.isfinite(result.temperature)
    assert math.isfinite(result.temperature_dynamics)
    assert math.isnan(result.log_rate_over_reactant)
    assert result.modes is None and result.negative_modes is None
    assert result.iterations >= 1
    assert result.optimizer_calls >= 1
    assert result.measure_calls >= 1
    assert result.dynamics_calls >= 1
    assert result.rate_calls == 0
    phases = result.surface_calls
    assert phases["seed"] + phases["optimization"] == result.optimizer_calls
    assert phases["path_preparation"] + phases["quadrature"] == result.measure_calls
    assert phases["total"] == sum(count for phase, count in phases.items() if phase != "total")
    exact_action = math.pi * (math.sqrt(2.0) - math.sqrt(0.5))
    exact_half = math.pi * math.sqrt(2.0)
    slope = 0.5 * math.sqrt(0.75)
    spacing = float(optimized[-1, 0] - optimized[0, 0]) / (optimized.shape[0] - 1)
    slack = math.sqrt(spacing / (8.0**4) / slope)
    assert abs(result.action - exact_action) <= slack
    assert abs(result.half_period - exact_half) <= slack


def test_noise_that_decides_the_period_is_reported() -> None:
    positions, energy, _ = eckart_seed()
    masses = np.array([1.0])

    def noisy(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        value, gradient = eckart(x)
        draw = np.random.default_rng(zlib.crc32(np.ascontiguousarray(x).tobytes()))
        return value + 1e-7 * draw.normal(), gradient

    exact = lineb_solve(eckart, positions, masses, energy, 1e-5, 1e-5)
    assert exact.energy_noise is None
    result = lineb_solve(noisy, positions, masses, energy, 1e-5, 1e-5)
    assert result.energy_noise == pytest.approx(1e-7, rel=0.95)
    assert result.action == pytest.approx(exact.action, rel=1e-5)
    assert result.surface_calls["quadrature"] < 3000


def test_lineb_batches_callback_rows_without_changing_the_solution() -> None:
    positions, energy, tolerance = eckart_seed()
    arguments = (positions, np.ones(1), energy, tolerance, tolerance)
    scalar_sizes = []
    batch_sizes = []

    def held(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        energy, gradient = eckart(x)
        return energy + (x[:, 1:] ** 2).sum(1) / 2, gradient + x * [0, 1, 1]

    def scalar_surface(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        scalar_sizes.append(len(x))
        assert len(x) == 1
        return held(x)

    def batch_surface(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        batch_sizes.append(len(x))
        energies, gradients = zip(*(held(x[i : i + 1]) for i in range(len(x))))
        return np.concatenate(energies), np.concatenate(gradients)

    scalar = lineb_solve(scalar_surface, *arguments, max_steps=500, beads=8)
    batch = lineb_solve(batch_surface, *arguments, max_steps=500, beads=8, batch_surface=True)

    assert len(positions) in batch_sizes
    assert len(batch_sizes) < len(scalar_sizes)
    assert sum(batch_sizes) == sum(scalar_sizes) == batch.surface_calls["total"]
    assert batch.surface_calls == scalar.surface_calls
    assert batch.iterations == scalar.iterations
    np.testing.assert_array_equal(batch.positions, scalar.positions)
    assert batch.action == scalar.action
    assert batch.temperature == scalar.temperature
    assert batch.log_rate_over_reactant == scalar.log_rate_over_reactant


def test_rate_uses_the_same_energy_zero_as_the_reactant_partition() -> None:
    positions, energy, tol = eckart_seed()

    def solve(offset: float) -> LinebResult:
        def confined(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            value, grad = eckart(x)
            transverse = x.reshape(1, 3)[:, 1:]
            grad[:, 1:] = 2 * transverse
            return value + offset + (transverse**2).sum(), grad

        return lineb_solve(
            confined, positions, np.ones(1), energy + offset, tol, tol,
            molecular=False, max_steps=500, beads=8,
        )

    base = solve(0.0)
    shifted = solve(0.125)
    assert math.isfinite(base.log_rate_over_reactant)
    assert base.rate_calls > 0
    assert base.modes == 8 * 3 - 1
    assert base.negative_modes == 1
    assert shifted.temperature == pytest.approx(base.temperature, rel=1e-7)
    # In the default reduced units k_B = 1, and k Z_r carries exp(-βV).
    difference = shifted.log_rate_over_reactant - base.log_rate_over_reactant
    assert difference == pytest.approx(-0.125 / base.temperature, rel=1e-6)


def test_lineb_solve_rejects_shape_mismatches() -> None:
    positions = np.zeros((3, 6), dtype=np.float64)
    masses = np.array([1.0], dtype=np.float64)

    def surface(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        raise AssertionError(x.shape)

    with pytest.raises(ValueError, match="3 \\* n_atoms"):
        lineb_solve(surface, positions, masses, 0.1, 1e-3, 1e-3, max_steps=1)

    short = np.zeros((2, 3), dtype=np.float64)
    with pytest.raises(ValueError, match="three images"):
        lineb_solve(surface, short, masses, 0.1, 1e-3, 1e-3, max_steps=1)

    one_atom = np.zeros((3, 3), dtype=np.float64)
    with pytest.raises(ValueError, match="two atoms"):
        lineb_solve(
            surface,
            one_atom,
            masses,
            0.1,
            1e-3,
            1e-3,
            molecular=True,
            max_steps=1,
        )


@pytest.mark.parametrize("adjacent", [False, True])
def test_molecule_on_a_fixed_surface_is_refused(adjacent: bool) -> None:
    def surface(x: np.ndarray, field: float) -> tuple[np.ndarray, np.ndarray]:
        first, second = x.reshape(2, 3)
        bond = np.linalg.norm(second - first)
        height = 1 / np.cosh(bond - 2) ** 2
        pull = -2 * height * np.tanh(bond - 2) * (second - first) / bond
        energy = height + field * (first**2).sum() / 2
        return np.array([energy]), np.concatenate([field * first - pull, pull]).reshape(1, 6)

    positions = np.zeros((9, 6))
    positions[:, 3] = 2 + 0.9 * np.linspace(-np.arccosh(2), np.arccosh(2), 9)
    masses = np.array([4.0, 1.0])

    def solve(field: float, **options) -> LinebResult:
        return lineb_solve(
            lambda x: surface(x, field), positions, masses, 0.25, 1e-2, 1e-2,
            endpoint_convergence=True, **options,
        )

    aligned = dict(molecular=True, adjacent_alignment=adjacent)
    assert solve(0.0, **aligned).action > 0
    assert solve(1.0, molecular=False).action > 0
    with pytest.raises(RuntimeError, match="molecular=False"):
        solve(1.0, **aligned)
    with pytest.raises(RuntimeError, match="molecular=False"):
        lineb_rate_from_hessians(
            lambda x: surface(x, 1.0), positions, masses, 0.25, 8, np.zeros((9, 6, 6)), **aligned
        )


def collinear_transfer(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """A light atom between two others, on a line at rest."""
    atoms = x.reshape(3, 3)
    first, second = np.diff(atoms, axis=0)
    a, b = np.linalg.norm(first), np.linalg.norm(second)
    height = 1 / np.cosh((a - b) / 2) ** 2
    slope = -height * np.tanh((a - b) / 2)
    stretch = 3 * (a + b - 4)
    cosine = first @ second / (a * b)
    pull = (slope + stretch) * first / a - 0.6 * (second / b - cosine * first / a) / a
    push = (stretch - slope) * second / b - 0.6 * (first / a - cosine * second / b) / b
    energy = height + 1.5 * (a + b - 4) ** 2 + 0.6 * (1 - cosine)
    return np.array([energy]), np.concatenate([-pull, pull - push, push]).reshape(1, 9)


def test_a_linear_molecule_from_a_bent_start_has_two_rotations() -> None:
    masses = np.array([1.0, 2.0, 1.0])
    part = np.linspace(-1, 1, 15)
    options = dict(hbar=0.2, molecular=True)

    def hessian(x: np.ndarray) -> np.ndarray:
        def slope(step: np.ndarray) -> np.ndarray:
            ahead, behind = collinear_transfer(x + step)[1], collinear_transfer(x - step)[1]
            return (ahead - behind)[0] / 2e-5

        rows = np.array([slope(step) for step in 1e-5 * np.eye(9)])
        return (rows + rows.T) / 2

    def rate(bow: float) -> LinebResult:
        positions = np.zeros((15, 9))
        positions[:, 0], positions[:, 6] = -2, 2
        positions[:, 3] = np.arccosh(0.4**-0.5) * part
        positions[:, 4] = bow * (1 - part**2)
        path = lineb_solve(
            collinear_transfer, positions, masses, 0.4, 1e-5, 1e-5, max_steps=8000, **options
        ).positions
        hessians = np.array([hessian(x) for x in path])
        return lineb_rate_from_hessians(
            collinear_transfer, path, masses, 0.4, 32, hessians, **options
        )

    straight, bent = rate(0.0), rate(0.05)
    assert straight.modes == bent.modes == 9 * 32 - 6
    assert bent.log_rate_over_reactant == pytest.approx(straight.log_rate_over_reactant, abs=1e-3)


def solve_pair(held=(0.0, 0.0, 0.0), sideways=(0.0, 0.0), noise=0.0, edge=np.inf, error=ValueError, **options):
    """The rate of a bond that stretches over a barrier along x. Springs hold
    its first atom, and its second one across the bond."""
    held, sideways = np.array(held), np.array([0.0, *sideways])

    def surface(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        first, second = x.reshape(2, 3)
        if np.abs(second[1:]).max() > edge:
            raise error("outside of the table")
        bond = np.linalg.norm(second - first)
        height = 1 / np.cosh(bond - 2) ** 2
        pull = -2 * height * np.tanh(bond - 2) * (second - first) / bond
        energy = height + (held * first**2 + sideways * second**2).sum() / 2
        gradient = np.concatenate([held * first - pull, sideways * second + pull])
        return np.array([energy]), (gradient + noise * np.sin(1e4 * x + np.arange(6))).reshape(1, 6)

    positions = np.zeros((9, 6))
    positions[:, 3] = 2 + 0.9 * np.linspace(-np.arccosh(2), np.arccosh(2), 9)
    return lineb_solve(
        surface, positions, np.array([4.0, 1.0]), 0.25, 1e-2, 1e-2,
        **{"endpoint_convergence": True, "beads": 8, **options},
    )


@pytest.mark.parametrize("options", [{}, {"interpolated_hessian": True}])
@pytest.mark.parametrize("noise", [0.0, 1e-5])
def test_a_free_molecule_without_alignment_has_no_rate(options: dict, noise: float) -> None:
    with pytest.raises(RuntimeError, match="the molecule moves or turns, .* set molecular=True"):
        solve_pair(noise=noise, **options)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        solve_pair(noise=noise, beads=0)
        solve_pair(noise=noise, molecular=True)
        solve_pair([0.1] * 3, [0.1] * 2, noise, **options)


def test_a_rate_names_the_motions_that_a_surface_leaves_free() -> None:
    axis = r"turns about \(0.00, 0.00, 1.00\), so"
    with pytest.raises(RuntimeError, match=f"exactly one. The energy doesn't change when the molecule {axis}"):
        solve_pair([0.1] * 3, [0.0, 0.1])
    wall = r"moves along \(1.00, 0.00, 0.00\) and \(0.00, 1.00, 0.00\) and "
    with pytest.raises(RuntimeError, match=wall + axis):
        solve_pair([0.0, 0.0, 0.1], [0.0, 0.1])
    with pytest.warns(RuntimeWarning, match=r"molecule moves along \(1.00, 0.00, 0.00\), so .* and is wrong") as seen:
        # The weak spring keeps rounding from turning the shift along x down.
        solve_pair([1e-5, 0.0, 0.1], [0.1, 0.1])
    assert [warning.filename for warning in seen] == [__file__]


@pytest.mark.parametrize("away", [0.0, 1e-3, 2.0])
def test_springs_hold_atoms_that_meet_in_one_point(away: float) -> None:
    springs = np.array([1.0, 0.7, 0.9, 1.2, 0.8])

    def surface(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        along, off = x[:, 0], x[:, 1:] - [0, 0, away, 0, 0]
        height = np.cosh(along) ** -2
        slope = -2 * height * np.tanh(along)
        return height + (springs * off**2).sum(1) / 2, np.column_stack([slope, springs * off])

    seed = np.zeros((13, 6))
    seed[:, 0] = np.linspace(-1.03, 1.03, 13)
    seed[:, 3] = away
    for more in ({}, {"interpolated_hessian": True}, {"relax_ring": True}):
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            rate = lineb_solve(
                surface, seed, np.ones(2), 0.4, 1e-3, 1e-3,
                endpoint_kappa=0.2, beads=32, batch_surface=True, max_steps=3000, **more,
            )
        assert rate.negative_modes == 1
        assert rate.log_rate_hessian_error is not None


def test_a_rate_does_not_fail_where_only_a_moved_copy_does() -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with pytest.raises(RuntimeError, match="as in a molecule without molecular=True"):
            solve_pair(edge=0.1)
    with pytest.raises(KeyboardInterrupt):
        solve_pair(edge=0.1, error=KeyboardInterrupt)
    with pytest.raises(ValueError, match="outside of the table"):
        solve_pair(edge=-1.0)


def test_a_rate_of_a_band_that_has_not_converged_warns() -> None:
    def surface(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        height = np.cosh(x[:, 0]) ** -2
        off = x[:, 1] - 0.6 * height
        slope = -2 * height * np.tanh(x[:, 0])
        gradient = np.stack([slope * (1 - 2.4 * off), 4 * off, x[:, 2]], axis=1)
        return height + 2 * off**2 + x[:, 2] ** 2 / 2, gradient

    def rate(positions: np.ndarray) -> LinebResult:
        step = 1e-5 * np.eye(3)
        hessians = np.stack([(surface(x + step)[1] - surface(x - step)[1]) / 2e-5 for x in positions])
        return lineb_rate_from_hessians(
            surface, positions, np.ones(1), 0.4, 128, hessians, hbar=0.1, batch_surface=True
        )

    options = {"hbar": 0.1, "batch_surface": True, "max_steps": 5000}
    straight = np.zeros((11, 3))
    straight[:, 0] = np.linspace(-1.05, 1.05, 11)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        path = lineb_solve(surface, straight, np.ones(1), 0.4, 1e-5, 1e-5, **options)
        assert path.log_rate_path_error is None
        converged = rate(path.positions)
    assert converged.log_rate_path_error < 0.05
    near = path.positions * [1.0, 0.7, 1.0]
    with pytest.warns(RuntimeWarning, match="is no converged instanton") as seen:
        result = rate(near)
    assert [warning.filename for warning in seen] == [__file__]
    assert 1 < result.log_rate_path_error < np.inf
    with pytest.warns(RuntimeWarning, match="is too far from the ring"):
        assert rate(straight).log_rate_path_error == np.inf

    def solved(tolerance: float) -> LinebResult:
        return lineb_solve(
            surface, straight, np.ones(1), 0.4, tolerance, tolerance, beads=128, **options
        )

    with pytest.warns(RuntimeWarning, match="is no converged instanton .* set relax_ring=True"):
        loose = solved(0.02)
    assert 0.05 < loose.log_rate_path_error < np.inf
    with pytest.warns(RuntimeWarning, match="is too far from the ring .* set relax_ring=True"):
        assert solved(1e9).log_rate_path_error == np.inf
    assert not (converged.path_error_is_lower_limit or loose.path_error_is_lower_limit)


def test_a_rate_says_when_the_surface_hides_the_error_of_its_prefactor() -> None:
    def surface(x: np.ndarray, *, edge: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
        if (x[:, 1] < edge).any():
            raise ValueError("no forces beside the path")
        height = np.cosh(x[:, 0]) ** -2
        bent = x[:, 1] ** 2 - 0.09
        slope = [-2 * height * np.tanh(x[:, 0]), bent * x[:, 1] / 9, x[:, 2]]
        return height + bent**2 / 36 + x[:, 2] ** 2 / 2, np.stack(slope, axis=1)

    positions = np.zeros((21, 3))
    positions[:, 0] = np.linspace(-1.02, 1.02, 21)
    positions[:, 1] = 0.45
    step = 1e-5 * np.eye(3)
    hessians = np.stack([(surface(x + step)[1] - surface(x - step)[1]) / 2e-5 for x in positions])

    def rate(edge: float) -> LinebResult:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return lineb_rate_from_hessians(
                partial(surface, edge=edge),
                positions,
                np.ones(1),
                0.4,
                32,
                hessians,
                hbar=0.1,
                batch_surface=True,
            )

    whole, alone = rate(0.0), rate(0.42)
    assert alone.log_rate_over_reactant == whole.log_rate_over_reactant
    assert alone.log_rate_path_error < whole.log_rate_path_error - 0.2
    assert alone.path_error_is_lower_limit
    assert not whole.path_error_is_lower_limit


def test_a_rate_says_what_the_step_and_noise_of_its_hessians_do() -> None:
    def surface(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        height = np.cosh(x[:, 0]) ** -2
        bent = x[:, 1] ** 2 - 0.09
        slope = [-2 * height * np.tanh(x[:, 0]), bent * x[:, 1] / 9, x[:, 2]]
        return height + bent**2 / 36 + x[:, 2] ** 2 / 2, np.stack(slope, axis=1)

    seed = np.zeros((21, 3))
    seed[:, 0] = np.linspace(-1.02, 1.02, 21)
    seed[:, 1] = 0.3
    options = {"beads": 32, "hbar": 0.1, "batch_surface": True, "max_steps": 5000}

    def solve(forces: object, start: np.ndarray = seed, **more: object) -> LinebResult:
        return lineb_solve(forces, start, np.ones(1), 0.4, 1e-4, 1e-4, **options, **more)

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        right = solve(surface, interpolated_hessian=True)
    assert right.log_rate_hessian_error < 1e-3
    with pytest.warns(RuntimeWarning, match="the step puts the Hessians off: set a longer image_hessian_step"):
        long = solve(surface, interpolated_hessian=True, image_hessian_step=0.8)
    off = abs(long.log_rate_over_reactant - right.log_rate_over_reactant)
    assert 0.4 < off < long.log_rate_hessian_error < 3 * off
    assert long.log_rate_hessian_error <= long.log_rate_path_error
    assert not long.path_error_is_lower_limit

    solve = partial(solve, start=right.positions)

    def noisy(x: np.ndarray, *, phase: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
        # A function of the position, so that every platform has the same noise.
        energy, gradient = surface(x)
        mixed = 1e5 * x @ np.array([[1, 2, 3], [3, 1, 2], [2, 3, 1]]) + np.arange(3)
        return energy, gradient + 7e-7 * np.sin(mixed + phase)

    for images, phase in ((False, 4.0), (True, 0.0)):
        rough = partial(noisy, phase=phase)
        with pytest.warns(RuntimeWarning, match="noise in the forces or the step puts the Hessians off"):
            short = solve(rough, interpolated_hessian=images, image_hessian_step=1e-5)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            result = solve(rough, interpolated_hessian=images)
        assert short.log_rate_hessian_error > 0.5
        assert abs(result.log_rate_over_reactant - right.log_rate_over_reactant) < 0.05
        assert result.curvature_evaluations == short.curvature_evaluations + 2 * 3
    step = 1e-5 * np.eye(3)
    raw = np.stack([(noisy(x + step)[1] - noisy(x - step)[1]) / 2e-5 for x in right.positions])

    def rate(hessians: np.ndarray) -> LinebResult:
        return lineb_rate_from_hessians(
            surface, right.positions, np.ones(1), 0.4, 32, hessians, hbar=0.1, batch_surface=True
        )

    with pytest.warns(RuntimeWarning, match="the Hessians have noise: take them from forces with less noise"):
        assert rate(raw).log_rate_hessian_error > 0.5
    assert rate((raw + raw.transpose(0, 2, 1)) / 2).log_rate_hessian_error == 0


def ammonia() -> tuple[object, np.ndarray, np.ndarray, float]:
    """A bent molecule that turns over, as in NH3, and its band at half the barrier."""
    masses = np.array([14.007, 1.008, 1.008, 1.008])
    rest, height = np.cos(np.radians(107)), 1.9 * 3 * (0.5 + np.cos(np.radians(107))) ** 2

    def surface(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        atoms = x.reshape(-1, 4, 3)
        bonds = atoms[:, 1:] - atoms[:, :1]
        length = np.linalg.norm(bonds, axis=2, keepdims=True)
        unit = bonds / length
        cosine = unit @ unit.transpose(0, 2, 1)
        off = (cosine - rest) * (1 - np.eye(3))
        slope = 44 * (length - 1.012) * unit + 3.8 * (off @ unit - (off * cosine).sum(2, keepdims=True) * unit) / length
        energy = 22 * ((length - 1.012) ** 2).sum((1, 2)) + 0.95 * (off**2).sum((1, 2))
        return energy, np.concatenate([-slope.sum(1, keepdims=True), slope], axis=1).reshape(len(x), -1)

    turns = 2 * np.pi * np.arange(3) / 3
    seed = np.zeros((13, 4, 3))
    seed[:, 0, 2] = np.linspace(-0.4, 0.4, 13)
    seed[:, 1:, :2] = np.stack([np.cos(turns), np.sin(turns)], axis=1)
    seed[:, 1:, :2] *= np.sqrt(1.012**2 - seed[:, 0, 2] ** 2)[:, None, None]
    return surface, seed.reshape(13, 12), masses, height / 2


@pytest.mark.parametrize("relax_ring", [False, True])
def test_few_beads_for_a_stiff_bond_count_in_the_error(relax_ring: bool) -> None:
    surface, seed, masses, energy = ammonia()
    units = {"hbar": 0.0646541, "boltzmann": 8.617333e-5, "molecular": True, "batch_surface": True}
    band = lineb_solve(surface, seed, masses, energy, 1e-3, 1e-3, beads=0, max_steps=3000, **units).positions
    shifts = 1e-3 * np.eye(12)
    hessians = np.stack([(surface(x + shifts)[1] - surface(x - shifts)[1]) / 2e-3 for x in band])

    def rate(beads: int) -> LinebResult:
        return lineb_rate_from_hessians(
            surface, band, masses, energy, beads, hessians, relax_ring=relax_ring, **units
        )

    def value(rate: LinebResult, beads: int) -> float:
        return rate.log_rate_over_reactant + 6 * np.log(beads)

    near, right = (value(rate(beads), beads) for beads in (256, 512))
    right += (right - near) / 3
    for beads in (31, 32, 56):
        with pytest.warns(RuntimeWarning, match=f"because {beads} beads are few for its vibrations: use more beads, and an even number of them"):
            few = rate(beads)
        off = value(few, beads) - right
        assert off > 0.5
        assert 0.98 < few.log_rate_replica_error / off < 1.02
        assert few.log_rate_replica_error <= few.log_rate_path_error
        assert few.path_error_is_lower_limit == (beads % 2 == 1)
        if beads % 2 == 0:
            assert off < few.log_rate_path_error


def test_noise_that_turns_more_than_one_direction_down_stops_the_rate() -> None:
    surface, seed, masses, energy = ammonia()
    units = {"hbar": 0.0646541, "boltzmann": 8.617333e-5, "molecular": True, "batch_surface": True}
    draw = np.random.default_rng(3)

    def noisy(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        value, gradient = surface(x)
        return value, gradient + 1e-4 * draw.normal(size=gradient.shape)

    def solve(**more: object) -> LinebResult:
        return lineb_solve(noisy, seed, masses, energy, 1e-3, 1e-3, beads=32, max_steps=3000, **units, **more)

    assert solve().negative_modes == 1
    named = "the orbit has [0-9]+ negative modes, and a rate needs exactly one. Noise in the forces is large enough"
    for more in ({}, {"interpolated_hessian": True}):
        with pytest.raises(RuntimeError, match=named):
            solve(image_hessian_step=6e-6, **more)

    band = lineb_solve(surface, seed, masses, energy, 1e-3, 1e-3, beads=0, max_steps=3000, **units).positions
    shifts = 1e-3 * np.eye(12)
    exact = np.stack([(surface(x + shifts)[1] - surface(x - shifts)[1]) / 2e-3 for x in band])

    def rate(noise: float) -> LinebResult:
        hessians = exact + noise * draw.normal(size=exact.shape)
        hessians = (hessians + hessians.transpose(0, 2, 1)) / 2
        return lineb_rate_from_hessians(surface, band, masses, energy, 32, hessians, **units)

    assert rate(0.0).negative_modes == 1
    with pytest.raises(RuntimeError, match=named):
        rate(7.0)
    with pytest.raises(RuntimeError, match="noise in the forces hides in the Hessians whether the molecule"):
        rate(300.0)


def test_noise_in_the_hessians_does_not_raise_the_rate_on_average() -> None:
    surface, seed, masses, energy = ammonia()
    units = {"hbar": 0.0646541, "boltzmann": 8.617333e-5, "molecular": True, "batch_surface": True}
    band = lineb_solve(surface, seed, masses, energy, 1e-3, 1e-3, beads=0, max_steps=3000, **units).positions
    shifts = 1e-3 * np.eye(12)
    exact = np.stack([(surface(x + shifts)[1] - surface(x - shifts)[1]) / 2e-3 for x in band])
    draw = np.random.default_rng(11)

    def rate(noise: float) -> LinebResult:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            hessians = exact + noise * draw.normal(size=exact.shape)
            return lineb_rate_from_hessians(surface, band, masses, energy, 32, hessians, **units)

    right = rate(0.0)
    assert right.log_rate_noise_shift == 0
    rates = [rate(0.6) for _ in range(60)]
    off = np.array([r.log_rate_over_reactant for r in rates]) - right.log_rate_over_reactant
    taken = np.array([r.log_rate_noise_shift for r in rates])
    assert np.mean(off + taken) > 0.12
    assert abs(np.mean(off)) < 0.08
    assert all(abs(o) < r.log_rate_hessian_error for o, r in zip(off, rates, strict=True))
    assert all(t < r.log_rate_hessian_error for t, r in zip(taken, rates, strict=True))


def test_symmetric_hessians_of_a_molecule_show_their_noise() -> None:
    surface, seed, masses, energy = ammonia()
    units = {"hbar": 0.0646541, "boltzmann": 8.617333e-5, "molecular": True, "batch_surface": True}
    band = lineb_solve(surface, seed, masses, energy, 1e-3, 1e-3, beads=0, max_steps=3000, **units).positions
    shifts = 1e-3 * np.eye(12)
    exact = np.stack([(surface(x + shifts)[1] - surface(x - shifts)[1]) / 2e-3 for x in band])
    exact = (exact + exact.transpose(0, 2, 1)) / 2
    still = np.eye(12) - np.kron(np.ones((4, 4)) / 4, np.eye(3))

    def rate(hessians: np.ndarray, at: np.ndarray = band) -> LinebResult:
        return lineb_rate_from_hessians(surface, at, masses, energy, 128, hessians, **units)

    right = rate(exact)
    assert right.log_rate_hessian_error < 1e-4
    draw = np.random.default_rng(5)
    for _ in range(5):
        noise = 0.7 * draw.normal(size=exact.shape)
        raw, symmetric = exact + noise, exact + (noise + noise.transpose(0, 2, 1)) / 2
        for hessians in (raw, symmetric, still @ symmetric @ still):
            with pytest.warns(RuntimeWarning, match="the Hessians have noise"):
                found = rate(hessians)
            off = abs(found.log_rate_over_reactant - right.log_rate_over_reactant)
            assert off < found.log_rate_hessian_error < 3
            assert found.log_rate_noise_shift > 0


def test_a_ring_without_one_direction_down_has_no_rate() -> None:
    def surface(x: np.ndarray, *, across: float) -> tuple[np.ndarray, np.ndarray]:
        height = np.cosh(x[:, 0]) ** -2
        slope = [-2 * height * np.tanh(x[:, 0]), across * x[:, 1], x[:, 2]]
        return height + (across * x[:, 1] ** 2 + x[:, 2] ** 2) / 2, np.stack(slope, axis=1)

    seed = np.zeros((11, 3))
    seed[:, 0] = np.linspace(-1.4, 1.4, 11)
    options = {"beads": 32, "endpoint_kappa": 0.2, "batch_surface": True, "max_steps": 2000}
    others = "The path has not converged, crosses a saddle of a higher order, has too few Hessians or replicas, or has Hessians over too long a step. It can also be that nothing holds"
    for more in ({}, {"interpolated_hessian": True}):
        assert lineb_solve(partial(surface, across=1.0), seed, np.ones(1), 0.4, 1e-4, 1e-4, **options, **more).negative_modes == 1
        with pytest.raises(RuntimeError, match=f"the orbit has 2 negative modes, and a rate needs exactly one. {others}"):
            lineb_solve(partial(surface, across=-0.05), seed, np.ones(1), 0.4, 1e-4, 1e-4, **options, **more)

    def valley(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        height, off = np.cosh(x[:, 0]) ** -2, x[:, 1] - x[:, 0] ** 2
        slope = [-2 * height * np.tanh(x[:, 0]) - 2 * off * x[:, 0], off, x[:, 2]]
        return height + (off**2 + x[:, 2] ** 2) / 2, np.stack(slope, axis=1)

    bent = seed.copy()
    bent[:, 1] = seed[:, 0] ** 2
    for more in ({}, {"interpolated_hessian": True}):
        solve = partial(lineb_solve, valley, bent, np.ones(1), 0.4, 1e-3, 1e-3, **options, **more)
        assert solve(image_hessian_step=1e-3).negative_modes == 1
        with pytest.raises(RuntimeError, match="The step of the Hessians is long enough to put them off by that: take a shorter one"):
            solve(image_hessian_step=0.5)

    stiff = partial(surface, across=1.0)
    band = lineb_solve(stiff, seed, np.ones(1), 0.4, 1e-4, 1e-4, **(options | {"beads": 0})).positions
    hessians = np.stack([np.eye(3)] * len(band))
    with pytest.raises(RuntimeError, match=f"the orbit has no negative mode, and a rate needs exactly one. {others}"):
        lineb_rate_from_hessians(stiff, band, np.ones(1), 0.4, 32, hessians, batch_surface=True)


def test_a_ring_relaxes_only_on_request_and_says_what_came_of_it() -> None:
    def surface(x: np.ndarray, *, edge: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
        if (x[:, 1] < edge).any():
            raise ValueError("no forces beside the path")
        height = np.cosh(x[:, 0]) ** -2
        bent = x[:, 1] ** 2 - 0.09
        slope = [-2 * height * np.tanh(x[:, 0]), bent * x[:, 1] / 9, x[:, 2]]
        return height + bent**2 / 36 + x[:, 2] ** 2 / 2, np.stack(slope, axis=1)

    seed = np.zeros((21, 3))
    seed[:, 0] = np.linspace(-1.02, 1.02, 21)
    options = {"beads": 32, "hbar": 0.1, "batch_surface": True, "max_steps": 5000}

    def solve(bend: float, **more: object) -> LinebResult:
        seed[:, 1] = bend
        return lineb_solve(surface, seed, np.ones(1), 0.4, 2.5e-3, 2.5e-3, **options, **more)

    def value(result: LinebResult) -> float:
        return result.log_rate_over_reactant + 8 * result.half_period

    right = value(solve(0.3))
    band = solve(0.45)
    assert (band.ring_relaxed, band.ring_kept_reason) == (None, "")
    for more in ({}, {"interpolated_hessian": True}):
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            relaxed = solve(0.45, relax_ring=True, return_orbit=True, **more)
        assert (relaxed.ring_relaxed, relaxed.ring_kept_reason) == (True, "")
        assert abs(value(relaxed) - right) < 0.02 < 0.3 < abs(value(band) - right)
        assert relaxed.log_rate_path_error < 0.1
        assert np.abs(relaxed.orbit.positions[:, 1] - 0.3).max() < 1e-3

    far = "^the band is too far from the ring that is at rest at its temperature to tell how far log_rate_over_reactant is off: set relax_ring=True"
    with pytest.warns(RuntimeWarning, match=far):
        loose = solve(0.18)
    assert loose.log_rate_path_error == np.inf
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert abs(value(solve(0.18, relax_ring=True)) - right) < 0.02

    step = 1e-5 * np.eye(3)
    hessians = [(surface(x + step)[1] - surface(x - step)[1]) / 2e-5 for x in band.positions]

    def curled(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        energy, gradient = surface(x, edge=-np.inf)
        return energy, gradient + np.stack([x[:, 2], 0 * x[:, 0], -x[:, 0]], axis=1)

    def rate(forces: object, *, relax_ring: bool) -> LinebResult:
        return lineb_rate_from_hessians(
            forces,
            band.positions,
            np.ones(1),
            0.4,
            32,
            np.stack(hessians),
            hbar=0.1,
            batch_surface=True,
            relax_ring=relax_ring,
        )

    given = rate(surface, relax_ring=True)
    assert given.ring_relaxed
    assert abs(value(given) - right) < 0.02
    with pytest.warns(RuntimeWarning, match="puts the Hessians at the relaxed ring off: use forces with less noise"):
        off = rate(curled, relax_ring=True)
    assert off.ring_relaxed
    assert off.log_rate_hessian_error > 0.5
    hidden = partial(surface, edge=0.42)
    alone = rate(hidden, relax_ring=False)
    with pytest.warns(RuntimeWarning, match="did not relax, because surface evaluation failed"):
        kept = rate(hidden, relax_ring=True)
    assert kept.ring_relaxed is False
    assert "surface evaluation failed" in kept.ring_kept_reason
    assert kept.log_rate_over_reactant == alone.log_rate_over_reactant
    assert kept.log_rate_path_error == alone.log_rate_path_error


def test_lineb_fixed_endpoint_coefficient() -> None:
    positions, energy, _ = eckart_seed()
    result = lineb_solve(eckart, positions, np.ones(1), energy, 0.5, 0.5, endpoint_kappa=0.2)
    assert result.temperature == pytest.approx(1 / (2 * result.half_period))


def test_lineb_solve_preserves_callback_exceptions() -> None:
    positions, energy, tol = eckart_seed(n_images=5)
    masses = np.array([1.0], dtype=np.float64)

    class Boom(RuntimeError):
        pass

    def surface(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        raise Boom("lineb-callback")

    with pytest.raises(Boom, match="lineb-callback"):
        lineb_solve(surface, positions, masses, energy, tol, tol, max_steps=2, beads=0)


@pytest.mark.parametrize("beads", [7, 8])
def test_rate_orbit_uses_measured_coordinates_without_surface_calls(beads: int) -> None:
    positions, energy, tol = eckart_seed()
    masses = np.array([2.0])
    observed = {}

    def surface(x):
        value, grad = eckart(x)
        transverse = x.reshape(1, 3)[:, 1:]
        grad[:, 1:] = 2 * transverse
        observed[x.tobytes()] = grad.copy().reshape(-1)
        return value + (transverse**2).sum(), grad

    args = (surface, positions, masses, energy, tol, tol)
    plain = lineb_solve(*args, max_steps=500, beads=beads)
    observed.clear()
    result = lineb_solve(*args, max_steps=500, beads=beads, return_orbit=True)
    assert plain.orbit is None
    assert result.surface_calls == plain.surface_calls
    assert result.log_rate_over_reactant == plain.log_rate_over_reactant
    orbit = result.orbit
    assert orbit is not None
    q = orbit.positions
    assert q.shape == (beads, 3)
    for row, gradient in zip(q, orbit.gradients, strict=True):
        np.testing.assert_array_equal(observed[row.tobytes()], gradient)
    np.testing.assert_array_equal(q[1:], q[:0:-1])
    dt = 2 * result.half_period / beads
    residual = orbit.gradients + masses[0] * (
        (q - np.roll(q, 1, axis=0)) + (q - np.roll(q, -1, axis=0))
    ) / dt**2
    assert orbit.max_abs_residual == pytest.approx(np.abs(residual).max(), abs=1e-13)
    assert orbit.rms_residual == pytest.approx(np.sqrt(np.mean(residual**2)), abs=1e-13)
    assert abs(residual[orbit.max_bead, orbit.max_coordinate]) == pytest.approx(orbit.max_abs_residual)


def test_interpolated_force_clock_uses_one_gradient_per_path_image() -> None:
    positions, energy, tol = eckart_seed()
    evaluations = 0

    def surface(x):
        nonlocal evaluations
        evaluations += x.shape[0]
        value, grad = eckart(x)
        transverse = x.reshape(1, 3)[:, 1:]
        grad[:, 1:] = 2 * transverse
        return value + (transverse**2).sum(), grad

    result = lineb_solve(
        surface, positions, np.ones(1), energy, tol, tol,
        max_steps=500, beads=16, return_orbit=True, interpolated_force_clock=True,
    )
    assert result.surface_calls["total"] == evaluations
    assert result.dynamics_calls == len(positions) + 1
    assert result.turning is not None
    assert result.turning["launch_image"] in (0, len(positions)-1)
    assert result.half_period == result.half_period_dynamics
    assert result.temperature == result.temperature_dynamics
    assert result.orbit is not None
    assert result.orbit.positions.shape == (16, 3)
    assert result.orbit.positions[0, 0] < 0 < result.orbit.positions[8, 0]



@pytest.mark.parametrize("beads", [7, 8])
def test_interpolated_hessian_orbit_reuses_each_measured_replica(beads):
    positions, energy, tol = eckart_seed(5)
    observed = []
    def surface(x):
        value, grad = eckart(x)
        transverse = x[:, 1:]
        grad[:, 1:] = 2 * transverse
        observed.append((x.copy(), grad.copy()))
        return value + (transverse**2).sum(), grad

    args = (surface, positions, np.ones(1), energy, tol, tol)
    kwargs = dict(max_steps=500, beads=beads, interpolated_hessian=True, image_hessian_step=0.005)
    plain = lineb_solve(*args, **kwargs)
    assert plain.surface_calls["total"] == len(observed)
    observed.clear()
    result = lineb_solve(*args, **kwargs, return_orbit=True)
    assert result.surface_calls == plain.surface_calls
    assert result.surface_calls["total"] == len(observed)
    assert result.curvature_evaluations == 2*positions.size
    assert result.bead_evaluations == beads
    assert result.image_hessian_step == 0.005
    # The error of the band may take more, after the orbit.
    beside = result.rate_calls - 2*positions.size - beads
    assert beside >= 0
    orbit = observed[len(observed)-beside-beads:len(observed)-beside]
    assert result.log_rate_over_reactant == plain.log_rate_over_reactant
    assert result.orbit is not None
    np.testing.assert_array_equal(result.orbit.positions,np.concatenate([row for row, _ in orbit]))
    np.testing.assert_array_equal(result.orbit.gradients,np.concatenate([g for _,g in orbit]))


def test_hessian_step_lost_in_rounding_is_an_error():
    positions, energy, tol = eckart_seed(5)
    positions[:, 0] += 4

    def surface(x):
        value, grad = eckart(x - np.array([4.0, 0.0, 0.0]))
        grad[:, 1:] = 2 * x[:, 1:]
        return value + (x[:, 1:] ** 2).sum(), grad

    def rate(step):
        return lineb_solve(
            surface, positions, np.ones(1), energy, tol, tol, max_steps=500, beads=16,
            interpolated_hessian=True, image_hessian_step=step,
        ).log_rate_over_reactant

    assert rate(1e-10) == pytest.approx(rate(1e-4), abs=1e-3)
    for step in (1e-11, 1e-15, 1e-16):
        with pytest.raises(RuntimeError, match=f"the step {step:.0e} "):
            rate(step)


@pytest.mark.parametrize(
    ("result", "message"),
    [
        (lambda n, d: (np.zeros((n, 1)), np.zeros((n, d))), "energy needs 1 dimensions"),
        (lambda n, d: (np.zeros(n), np.zeros((n, d + 1))), "gradient axis 1 needs length"),
        (lambda n, d: (np.zeros(n), np.zeros((n, d), complex)), "gradient must have a real numeric dtype"),
        (lambda n, d: ([0.0] * n, np.zeros((n, d))), "energy must be a CPU array"),
    ],
)
def test_callback_array_contract(result, message):
    positions, energy, tol = eckart_seed()
    with pytest.raises(ValueError, match=message):
        lineb_solve(lambda x: result(*x.shape), positions, np.ones(1), energy, tol, tol)


def test_callback_accepts_real_cpu_conversion_and_retained_positions():
    positions, energy, tol = eckart_seed()
    retained = []
    def surface(x):
        e, g = eckart(x)
        if not retained:
            retained.append((x, x.copy()))
        # Store gradients in alternating columns of a wider float32 array.
        packed = np.zeros((len(x), 2 * x.shape[1]), dtype=np.float32)
        packed[:, ::2] = g
        return e.astype(np.float32), packed[:, ::2]

    def contiguous(x):
        e, g = eckart(x)
        return e.astype(np.float32).astype(float), g.astype(np.float32).astype(float)

    ref = lineb_solve(contiguous, positions, np.ones(1), energy, tol, tol)
    result = lineb_solve(surface, positions, np.ones(1), energy, tol, tol)
    np.testing.assert_array_equal(result.positions, ref.positions)
    assert result.action == ref.action
    np.testing.assert_array_equal(*retained[0])


def test_single_bead_fails_before_surface_evaluation():
    positions, energy, tol = eckart_seed()
    def unused(x):
        pytest.fail("an invalid bead count reached the surface")

    with pytest.raises(ValueError, match="zero or at least two"):
        lineb_solve(unused, positions, np.ones(1), energy, tol, tol, beads=1)


@pytest.mark.parametrize(
    ("method", "extra"),
    [
        ("fire2", {}),
        ("fire2", {"fire_variant": "guenole2020"}),
        ("fire", {}),
        ("lbfgs", {"lbfgs_memory": 8}),
        ("lbfgs", {"lbfgs_memory": 8, "lbfgs_h0": 0.2}),
        ("bb", {}),
        ("quickmin", {"quickmin_adapt": False}),
        ("ode12r", {}),
        ("projected-verlet", {}),
    ],
)
def test_rgmin_force_driven_methods_converge_to_common_action(method, extra):
    positions, energy, tol = eckart_seed()
    ref = lineb_solve(eckart, positions, np.ones(1), energy, tol, tol, max_steps=600)
    res = lineb_solve(
        eckart, positions, np.ones(1), energy, tol, tol,
        max_steps=600, method=method, **extra,
    )
    assert res.action == pytest.approx(ref.action, abs=1e-4)
    assert res.temperature == pytest.approx(ref.temperature, rel=1e-3)


@pytest.mark.parametrize("factor", [-1.0, 27.2114, 1.889726, 0.529177])
def test_forces_that_do_not_match_the_energies_are_named(factor: float) -> None:
    positions, energy, tol = eckart_seed()

    def scaled(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        value, gradient = eckart(x)
        return value, factor * gradient

    with pytest.raises(RuntimeError, match="forces do not match the energies"):
        lineb_solve(scaled, positions, np.array([1.0]), energy, tol, tol, max_steps=500)


@pytest.mark.parametrize(("factor", "blamed"), [(1.0, False), (-1.0, True), (27.2114, True)])
def test_a_stopped_search_blames_only_wrong_forces(factor: float, blamed: bool) -> None:
    """The images alone give right forces a scale of about 0.3 on this barrier."""
    energy = 0.003
    turn = math.acosh(1.0 / math.sqrt(energy))

    def lopsided(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        place = np.asarray(x, dtype=np.float64).reshape(-1, 3)
        width = np.where(place[:, 0] < 0.0, 1.0, 5.0)
        height = np.cosh(place[:, 0] / width) ** -2
        gradient = 2.0 * place
        gradient[:, 0] = -2.0 * height * np.tanh(place[:, 0] / width) / width
        return height + place[:, 1] ** 2 + place[:, 2] ** 2, factor * gradient

    seed = np.zeros((7, 3))
    seed[:, 0] = np.linspace(-turn, 5.0 * turn, 7)
    seed[:, 1] = 0.1 * np.sin(np.linspace(0.0, np.pi, 7))
    with pytest.raises(RuntimeError, match="LI-NEB exhausted") as stopped:
        lineb_solve(lopsided, seed, np.array([1.0]), energy, 1e-9, 1e-9, max_steps=1)
    assert ("do not match the energies" in str(stopped.value)) == blamed


def test_rgmin_method_validation_errors():
    positions, energy, tol = eckart_seed()
    with pytest.raises(ValueError, match="unknown LI-NEB method"):
        lineb_solve(eckart, positions, np.ones(1), energy, tol, tol, method="not-a-method")
    with pytest.raises(RuntimeError, match="projected_verlet"):
        lineb_solve(
            eckart, positions, np.ones(1), energy, tol, tol,
            method="lbfgs", projected_verlet=True,
        )
    with pytest.raises(RuntimeError, match="lbfgs_h0"):
        lineb_solve(eckart, positions, np.ones(1), energy, tol, tol, method="fire2", lbfgs_h0=0.2)


@pytest.mark.parametrize("beads", [65537, 2**40, 2**62])
def test_too_many_beads_are_an_error(beads: int) -> None:
    positions, energy, tol = eckart_seed()
    masses = np.array([1.0])
    for orbit in (False, True):
        with pytest.raises(ValueError, match="beads must be at most 65536"):
            lineb_solve(eckart, positions, masses, energy, tol, tol, beads=beads, return_orbit=orbit)
    with pytest.raises(ValueError, match="beads must be at most 65536"):
        lineb_rate_from_hessians(eckart, positions, masses, energy, beads, np.zeros((len(positions), 3, 3)))
    with pytest.raises(RuntimeError, match="from 1 to 4096 Simpson pairs"):
        lineb_solve(eckart, positions, masses, energy, tol, tol, quadrature_pairs=beads)


def test_lineb_rate_from_hessians_matches_full_interpolated_rate():
    positions, energy, tol = eckart_seed()
    masses = np.array([1.0], dtype=np.float64)

    def confined(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        row = np.ascontiguousarray(x, dtype=np.float64).reshape(-1, 3)
        e = np.empty(len(row), dtype=np.float64)
        g = np.zeros_like(row)
        for i in range(len(row)):
            s = 1.0 / math.cosh(row[i, 0])
            e[i] = s * s + row[i, 1] ** 2 + 2.0 * row[i, 2] ** 2
            g[i, 0] = -2.0 * s * s * math.tanh(row[i, 0])
            g[i, 1] = 2.0 * row[i, 1]
            g[i, 2] = 4.0 * row[i, 2]
        return e, g

    full = lineb_solve(
        confined,
        positions,
        masses,
        energy,
        tol,
        tol,
        max_steps=600,
        beads=16,
        interpolated_hessian=True,
        batch_surface=True,
    )
    opt_pos = np.asarray(full.positions, dtype=np.float64)
    all_supports = list(range(len(opt_pos)))
    all_hessians = np.zeros((len(all_supports), 3, 3), dtype=np.float64)
    for k, idx in enumerate(all_supports):
        x0 = opt_pos[idx, 0]
        s = 1.0 / math.cosh(x0)
        t = math.tanh(x0)
        all_hessians[k, 0, 0] = 4.0 * s * s * t * t - 2.0 * s**4
        all_hessians[k, 1, 1] = 2.0
        all_hessians[k, 2, 2] = 4.0

    exact = lineb_rate_from_hessians(
        confined,
        opt_pos,
        masses,
        energy,
        16,
        all_hessians,
        support_indices=all_supports,
        batch_surface=True,
    )
    assert exact.negative_modes == full.negative_modes == 1
    assert exact.modes == full.modes
    assert exact.log_rate_over_reactant == pytest.approx(full.log_rate_over_reactant, abs=2e-2)
    assert exact.rate_calls == 16 < full.rate_calls

    supports = [0, 2, 4, 6, 8]
    sub = lineb_rate_from_hessians(
        confined,
        opt_pos,
        masses,
        energy,
        16,
        all_hessians[supports],
        support_indices=supports,
        batch_surface=True,
    )
    assert sub.negative_modes == full.negative_modes == 1
    assert sub.modes == full.modes
    assert sub.log_rate_over_reactant == pytest.approx(full.log_rate_over_reactant, abs=1e-1)
    assert sub.rate_calls == 16 < full.rate_calls


def test_gpridge_multipass_oie_active_learning_python():
    import json

    positions, energy, tol = eckart_seed()
    masses = np.array([1.0], dtype=np.float64)
    fields = json.dumps(
        {
            "lineb.searchModel": "gpridge",
            "gpridge.bandExtensions.maxOuterIterations": 6,
            "gpridge.bandExtensions.acquisitionBatch": 2,
            "gpridge.bandExtensions.localWindow": 32,
            "gpridge.bandExtensions.judgedAppendSigmas": 2.0,
            "gpridge.bandExtensions.trustRadius": 0.35,
            "gpridge.bandExtensions.activeFrozenRadius": 5.0,
        }
    )
    try:
        res = lineb_solve(
            eckart,
            positions,
            masses,
            energy,
            tol,
            tol,
            max_steps=400,
            beads=0,
            method="fire2",
            fire_variant="guenole2020",
            resolved_fields_json=fields,
            atomic_numbers=[1],
            frozen_atomic_numbers=[6, 6],
            frozen_positions=[-2.5, 0.0, 0.0, 2.5, 0.0, 0.0],
        )
    except (RuntimeError, ValueError) as exc:
        msg = str(exc)
        if "RGINSTANTON_GPRIDGE" in msg or "without GPRidge" in msg or "GPRIDGE_UNAVAILABLE" in msg:
            pytest.skip("wheel built without RGINSTANTON_GPRIDGE=ON")
        raise
    assert math.isfinite(res.action)
    assert res.search_counts["model_fits"] >= 1
    assert res.surface_calls["total"] > 0


def swinging_atom():
    """An atom of mass 1 that swings around a diatomic, at a fifth of the barrier."""
    dalton, barrier = 1822.888, 0.05
    a, b = 12 / 26, 14 / 26

    def surface(x):
        p = x.reshape(3, 3)
        bond, arm = p[1] - p[0], p[2] - a * p[0] - b * p[1]
        r, q = np.linalg.norm(bond), np.linalg.norm(arm)
        c = bond @ arm / (r * q)
        energy = 0.5 * (r - 2.2) ** 2 + 0.2 * (q - 2.6) ** 2 + barrier * (1 - c * c)
        turn = -2 * barrier * c
        along_bond = bond * ((r - 2.2) / r - turn * c / r**2) + arm * turn / (r * q)
        along_arm = arm * (0.4 * (q - 2.6) / q - turn * c / q**2) + bond * turn / (r * q)
        gradient = np.concatenate([-along_bond - a * along_arm, along_bond - b * along_arm, along_arm])
        return np.array([energy]), gradient.reshape(x.shape)

    angle = np.linspace(0.1, np.pi - 0.1, 17)
    seed = np.zeros((17, 9))
    seed[:, 0], seed[:, 3] = -1.1, 1.1
    seed[:, 6], seed[:, 7] = 2.6 * np.cos(angle), 2.6 * np.sin(angle)
    energy = 0.2 * barrier
    width, root = 5 * np.sqrt(dalton), np.sqrt(energy)
    options = dict(
        opt_tol=1e-5 * root, perp_tol=1e-5 * root, molecular=True, max_steps=60000,
        endpoint_convergence=True, spring=0.3 * root / width, endpoint_scale=0.3 * root / width,
        time_step=0.1 * np.sqrt(width / root), max_move=0.05 * width,
    )
    return surface, seed, dalton * np.array([12.0, 14.0, 1.008]), energy, options


def test_a_molecule_that_turns_far_takes_the_least_action_by_default() -> None:
    surface, seed, masses, energy, options = swinging_atom()
    default = lineb_solve(surface, seed, masses, energy, **options)
    # The minimum over the internal coordinates, without rotation.
    assert default.action == pytest.approx(45.38555, abs=1e-3)
    adjacent = lineb_solve(surface, seed, masses, energy, adjacent_alignment=True, **options)
    np.testing.assert_array_equal(default.positions, adjacent.positions)
    first = lineb_solve(surface, seed, masses, energy, adjacent_alignment=False, **options)
    assert first.action == pytest.approx(46.913, abs=1e-2)
