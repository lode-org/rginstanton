"""Batched energy and gradient callbacks for ASE systems evaluated by rgpot."""
import numpy as np


def rgpot_surface(atoms, calculator):
    """Bind atom ordering and cell to an existing rgpot RgpotCalculator.

    The callback accepts an array of shape (images, 3*atoms). Each row
    gets one energy and its gradient in eV and eV/Å from calculate_many.
    The caller retains the calculator handle and its backend settings.
    """
    template = atoms.copy()
    dof = 3 * len(template)

    def evaluate(positions):
        coordinates = np.asarray(positions, dtype=np.float64)
        if coordinates.ndim != 2 or coordinates.shape[1] != dof:
            raise ValueError(f"positions must have shape (images, {dof})")
        frames = []
        for image in coordinates:
            frame = template.copy()
            frame.set_positions(image.reshape(-1, 3), apply_constraint=False)
            frames.append(frame)
        rows = calculator.calculate_many(frames, properties=("energy", "forces"))
        energies = np.asarray([row["energy"] for row in rows], dtype=np.float64)
        gradients = -np.asarray([row["forces"] for row in rows], dtype=np.float64)
        return energies, np.ascontiguousarray(gradients.reshape(coordinates.shape))

    return evaluate
