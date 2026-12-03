"""One-atom Eckart barrier in reduced units."""
import numpy as np
from rginstanton import lineb_solve


def eckart(x):
    potential = 1 / np.cosh(x[:, 0]) ** 2
    gradient = np.zeros_like(x)
    gradient[:, 0] = -2 * potential * np.tanh(x[:, 0])
    return potential, gradient


energy = 0.25
turn = np.arccosh(energy ** -0.5)
images = np.zeros((9, 3))
images[:, 0] = np.linspace(-turn, turn, len(images))
result = lineb_solve(eckart, images, np.ones(1), energy, 1e-6, 1e-6,
                     max_steps=500, hbar=1., boltzmann=1., batch_surface=True)
print(f"Action {result.action:.6f}, temperature {result.temperature:.6f}")
print(result.surface_calls)
