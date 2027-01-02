"""Levels of anharmonic vibrations through the nanobind wrapper."""

from __future__ import annotations

import numpy as np
import pytest

from rginstanton import (
    Coordinate,
    log_partition,
    vibration_derivative,
    vibration_grid,
    vibration_kinetic,
    vibration_levels,
)

DEPTH, MASS = 10.0, 6.0


def morse(places: np.ndarray) -> np.ndarray:
    return DEPTH * (1.0 - np.exp(-places[:, 0])) ** 2


def morse_levels(count: int) -> np.ndarray:
    quanta = np.sqrt(2.0 * DEPTH / MASS) * (np.arange(count) + 0.5)
    return quanta - quanta**2 / (4.0 * DEPTH)


STRETCH = [Coordinate.line(-2.0, 12.0, MASS)]


def test_a_morse_oscillator_has_its_exact_levels() -> None:
    found = vibration_levels(morse, STRETCH, 6)
    off = np.abs(found.energies - morse_levels(6))
    assert np.all(off <= found.errors)
    assert np.all(found.errors < 1e-8)
    assert len(found) == 6 and found.waves is None
    assert found.range_errors.shape == found.momenta.shape == (6,)
    levels = morse_levels(4)
    below = vibration_levels(morse, STRETCH, below=levels[2:4].mean())
    np.testing.assert_allclose(below.energies, levels[:3], atol=1e-8)


def test_a_bend_with_a_stretch_has_pairs() -> None:
    def energy(places: np.ndarray) -> np.ndarray:
        r, x = places.T
        return 0.5 * r**2 + 2.0 * x**2

    pair = [Coordinate.plane(8.0, 1.0), Coordinate.line(-5.0, 5.0, 1.0)]
    found = vibration_levels(energy, pair, 3)
    assert np.all(np.abs(found.energies - [2.0, 3.0]) <= found.errors)
    assert found.degeneracies.tolist() == [1, 2]
    assert found.momenta.tolist() == [0, 1]

    whole = log_partition(energy, pair, 0.5, density=True)
    exact = -2.0 * np.log(2.0 * np.sinh(1.0)) - np.log(2.0 * np.sinh(2.0))
    assert abs(whole.value - exact) <= whole.error
    assert abs(whole.ground - 2.0) <= whole.ground_error
    places, weights = vibration_grid(pair, whole.counts)
    shares = whole.density * weights
    assert shares.sum() == pytest.approx(1.0, abs=1e-9)
    assert shares @ (0.5 * places[:, 0] ** 2) == pytest.approx(0.5 / np.tanh(1.0), abs=1e-5)
    assert log_partition(energy, pair, 0.5).density is None


def test_states_of_two_potentials_on_one_grid() -> None:
    line = [Coordinate.line(-9.0, 9.0, 1.0)]
    places, weights = vibration_grid(line, [80])
    x = places[:, 0]
    own = vibration_levels(0.5 * x**2, line, 3, states=True)
    moved = vibration_levels(0.5 * (x - 1.0) ** 2, line, 3, states=True)
    assert own.counts == (80,) and own.evaluations == 80
    assert abs(own.elements(moved)[0, 0]) == pytest.approx(np.exp(-0.25), abs=1e-9)
    assert abs(own.elements(own, x)[0, 1]) == pytest.approx(np.sqrt(0.5), abs=1e-9)
    np.testing.assert_allclose((weights[:, None] * own.waves**2).sum(axis=0), 1.0)
    at = own.waves_at(np.array([[0.3]]))
    assert abs(at[0, 0]) == pytest.approx(np.pi**-0.25 * np.exp(-0.045), abs=1e-9)
    ground = own.waves[:, 0]
    kinetic = vibration_kinetic(line[0], 80)
    slope = vibration_derivative(line[0], 80) @ ground
    assert weights @ (ground * (kinetic @ ground)) == pytest.approx(0.25, abs=1e-9)
    assert 0.5 * weights @ slope**2 == pytest.approx(0.25, abs=1e-9)
    with pytest.raises(ValueError, match="80 points"):
        own.elements(own, x[:5])
    with pytest.raises(RuntimeError, match="states"):
        vibration_levels(morse, STRETCH, 1).waves_at(np.zeros((1, 1)))


def test_a_turn_has_equal_levels() -> None:
    turn = [Coordinate.periodic(0.0, 2.0 * np.pi, 1.0)]
    found = vibration_levels(lambda places: np.zeros(len(places)), turn, 5)
    np.testing.assert_allclose(found.energies, [0.0, 0.5, 0.5, 2.0, 2.0], atol=1e-10)


def test_a_short_range_is_refused_by_name() -> None:
    with pytest.raises(RuntimeError, match="upper end 1"):
        vibration_levels(morse, [Coordinate.line(-2.0, 1.0, MASS)], 5)


def test_errors_of_the_potential_come_through() -> None:
    def fails(places: np.ndarray) -> np.ndarray:
        raise KeyError("no such place")

    with pytest.raises(KeyError, match="no such place"):
        vibration_levels(fails, STRETCH, 1)
    with pytest.raises(ValueError, match="energy"):
        vibration_levels(lambda places: np.zeros(3), STRETCH, 1)
    with pytest.raises(RuntimeError, match="NON_FINITE"):
        vibration_levels(lambda places: np.full(len(places), np.nan), STRETCH, 1)


def test_arguments_are_checked() -> None:
    with pytest.raises(ValueError, match="either"):
        vibration_levels(morse, STRETCH)
    with pytest.raises(ValueError, match="either"):
        vibration_levels(morse, STRETCH, 1, below=1.0)
    with pytest.raises(ValueError, match="one axis"):
        vibration_levels(np.zeros((4, 4)), STRETCH, 1)
    with pytest.raises(TypeError, match="callable"):
        vibration_levels("morse", STRETCH, 1)
    with pytest.raises(ValueError, match="tolerance"):
        vibration_levels(morse, STRETCH, 1, tolerance=-1.0)
    with pytest.raises(RuntimeError, match="mass"):
        vibration_levels(morse, [Coordinate.line(-2.0, 12.0, -1.0)], 1)
    assert repr(Coordinate.plane(2.0, 1.0)) == "Coordinate.plane(2.0, 1.0)"
    assert repr(STRETCH[0]) == "Coordinate.line(-2.0, 12.0, 6.0)"
