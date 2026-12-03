"""Evaluate two argon dimer configurations with the rgpot Lennard-Jones engine."""
import numpy as np
from ase import Atoms
from rgpot.ase import RgpotCalculator
from rginstanton.rgpot import rgpot_surface

atoms = Atoms("Ar2", positions=[[0., 0., 0.], [4., 0., 0.]], cell=[20., 20., 20.], pbc=True)
evaluate = rgpot_surface(atoms, RgpotCalculator("lj"))
coordinates = np.repeat(atoms.positions.reshape(1, -1), 2, axis=0)
coordinates[1, 3] += 0.01
energy, gradient = evaluate(coordinates)
print(energy)
print(gradient)
