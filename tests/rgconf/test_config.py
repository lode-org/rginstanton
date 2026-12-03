"""Configuration integration with the installed rgconf binding."""
import numpy as np

from rginstanton import lineb_solve, lineb_solve_from_ini


def test_direct_profile_matches_explicit_solver_and_supplies_cache_path():
    def barrier(x):
        energy = 1 / np.cosh(x[:, 0]) ** 2
        gradient = np.zeros_like(x)
        gradient[:, 0] = -2 * energy * np.tanh(x[:, 0])
        return energy, gradient

    band = np.zeros((9, 3))
    turn = np.arccosh(2.)
    band[:, 0] = np.linspace(-turn, turn, len(band))
    masses = np.ones(1)
    cache_paths = []
    settings = """[Main]
job = lineb
[Lineb]
energy = 0.25
opt_tol = 0.01
perp_tol = 0.01
molecular = false
beads = 0
hbar = 1.0
boltzmann = 1.0
result_cache = directory with spaces/cache=1
"""
    profiled = lineb_solve_from_ini(barrier, band, masses, settings,
                                    configure_cache=cache_paths.append)
    explicit = lineb_solve(barrier, band, masses, 0.25, 0.01, 0.01, molecular=False,
                           beads=0, hbar=1., boltzmann=1.)
    assert cache_paths == ["directory with spaces/cache=1"]
    np.testing.assert_array_equal(profiled.positions, explicit.positions)
    assert profiled.temperature == explicit.temperature
    assert profiled.surface_calls == explicit.surface_calls
