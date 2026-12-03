"""Batched energy and gradient callbacks for ASE systems evaluated by rgpot."""
import numpy as np


def rgpot_surface(atoms, calculator):
    """Bind atom ordering and cell to an existing rgpot RgpotCalculator.

    The callback accepts an array of shape (images, 3*atoms). Each row
    gets one energy and its gradient in eV and eV/Å. Cache-capable
    potentials use the bound native handle for every row.
    The caller retains the calculator handle and its backend settings.
    """
    template = atoms.copy()
    dof = 3 * len(template)

    def evaluate(positions):
        coordinates = np.asarray(positions, dtype=np.float64)
        if coordinates.ndim != 2 or coordinates.shape[1] != dof:
            raise ValueError(f"positions must have shape (images, {dof})")
        potential = calculator.potential
        if callable(getattr(potential, "set_cache", None)):
            energies = np.empty(len(coordinates), dtype=np.float64)
            gradients = np.empty(coordinates.shape, dtype=np.float64)
            for i, image in enumerate(coordinates):
                # rgpot prepares the kernel cell, including open axes and periodic tiling.
                geom = calculator._geometry(image.reshape(-1, 3), template.numbers,
                                            template.cell.array, template.pbc)
                energy, forces, _ = potential(geom.positions, geom.numbers, geom.box)
                row = geom.finish({"energy": energy, "forces": forces})
                energies[i] = row["energy"]
                gradients[i] = -row["forces"].ravel()
            return energies, gradients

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
