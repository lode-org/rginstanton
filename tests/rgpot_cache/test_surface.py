"""Integration checks against a cache-enabled rgpot Python build."""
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
