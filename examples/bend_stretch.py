"""Levels and ln Q of a bend with a stretch at a linear saddle, in atomic units.

The bend is an anharmonic one in two directions, and it gets softer as the bond gets longer.
"""
import numpy as np
from rginstanton import Coordinate, log_partition, vibration_levels

BOLTZMANN = 3.166811563e-6  # Hartree / K
BEND_MASS, STRETCH_MASS = 1700.0, 1900.0
STIFF_BEND, STIFF_STRETCH = 0.004, 0.18


def energy(places):
    bend, stretch = places.T
    softer = np.exp(-0.6 * stretch)
    return (0.5 * STIFF_BEND * softer * bend**2 + 0.002 * bend**4
            + 0.5 * STIFF_STRETCH * stretch**2 * (1 - 0.7 * stretch + 0.4 * stretch**2))


coordinates = [Coordinate.plane(3.5, BEND_MASS), Coordinate.line(-1.2, 1.6, STRETCH_MASS)]
found = vibration_levels(energy, coordinates, 8)
print("level (Hartree)  error    l  states")
for level in zip(found.energies, found.errors, found.momenta, found.degeneracies):
    print("{:.12f}   {:.1e}  {}  {}".format(*level))

bend, stretch = np.sqrt(STIFF_BEND / BEND_MASS), np.sqrt(STIFF_STRETCH / STRETCH_MASS)
print("T (K)  ln Q        error    harmonic")
for temperature in (150.0, 300.0, 600.0):
    beta = 1 / (BOLTZMANN * temperature)
    whole = log_partition(energy, coordinates, temperature, BOLTZMANN)
    harmonic = -sum(np.log(2 * np.sinh(0.5 * beta * w)) for w in (bend, bend, stretch))
    print(f"{temperature:5.0f}  {whole.value:.7f}  {whole.error:.1e}  {harmonic:.4f}")
