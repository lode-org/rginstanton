"""Integration checks against a cache-enabled rgpot Python build."""
from pathlib import Path

import numpy as np
import pytest
from ase import Atoms
from rgpot import LJPot, PotentialCache
from rgpot.ase import RgpotCalculator

from rginstanton.rgpot import rgpot_surface


@pytest.mark.parametrize("cell", [20.0, 4.0])
def test_native_cache_serves_repeated_images_and_preserves_gradient(tmp_path, cell):
    atoms = Atoms("Ar2", positions=[[0, 0, 0], [1.4, 0, 0]], cell=[cell] * 3, pbc=True)
    positions = atoms.positions.reshape(1, -1)
    repeated = np.repeat(positions, 2, axis=0)
    store = str(tmp_path / "results")
    params = dict(u0=1.0, psi=1.0, cutoff=3.0)

    def run(counts):
        cache = PotentialCache(store)
        potential = LJPot(**params)
        callback = rgpot_surface(atoms, RgpotCalculator(potential))
        potential.set_cache(cache)
        result = callback(repeated)
        assert cache.counts() == counts
        return result

    energies, gradients = run((1, 1))
    warm_energies, warm_gradients = run((0, 2))
    np.testing.assert_array_equal(energies, warm_energies)
    np.testing.assert_array_equal(gradients, warm_gradients)

    reference = RgpotCalculator(LJPot(**params))
    reference.calculate(atoms, properties=("energy", "forces"))
    np.testing.assert_allclose(energies, reference.results["energy"], rtol=1e-12)
    np.testing.assert_allclose(gradients[0], -reference.results["forces"].ravel(), atol=1e-12)
    energies_fd = []
    step = 1e-5
    for delta in (-step, step):
        displaced = atoms.copy()
        displaced.positions[1, 0] += delta
        reference.calculate(displaced, properties=("energy",))
        energies_fd.append(reference.results["energy"])
    np.testing.assert_allclose(gradients[0, 3], (energies_fd[1] - energies_fd[0]) / (2 * step),
                               rtol=2e-7, atol=1e-9)


def test_configured_cache_replays_each_physical_request(tmp_path):
    from rginstanton import lineb_solve_from_ini

    atoms = Atoms("Ar2", positions=[[1.3, 0, 0], [2.7, 0, 0]], cell=[4, 20, 20], pbc=True)
    r = np.linspace(1.2, 2.8, 9)
    band = np.zeros((len(r), 6))
    band[:, 0], band[:, 3] = 2-r/2, 2+r/2
    store = tmp_path / "configured"
    ini = f"[Main]\njob = lineb\n[Lineb]\nresult_cache = {store}\nenergy = -0.4\nbeads = 0\nmolecular = false\n"

    def solve():
        pot = LJPot(u0=1.0, psi=1.0, cutoff=3.0)
        evaluate = rgpot_surface(atoms, RgpotCalculator(pot))
        caches = []

        def attach(path):
            assert Path(path) == store
            caches.append(PotentialCache(path))
            pot.set_cache(caches[0])

        result = lineb_solve_from_ini(evaluate, band, atoms.get_masses(), ini,
                                      batch_surface=True, configure_cache=attach)
        return result, caches[0].counts()

    cold, (computed, served) = solve()
    warm, (warm_computed, warm_served) = solve()
    assert computed > 0 and computed+served == cold.surface_calls["total"]
    assert warm_computed == 0 and warm_served == warm.surface_calls["total"] == computed+served
    assert cold.temperature == warm.temperature
