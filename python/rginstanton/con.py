"""Bands in CON files and in readcon-db corpora.

Each image of a band is one frame. :class:`ConBand` gives the solver the atoms
that move, and puts the images of a path back into frames. A program that reads
a band from a CON file then reads the tunneling path in the same way.
"""
from dataclasses import dataclass

import numpy as np

# What a CON file declares, or has when it declares nothing.
_UNITS = {"length": "angstrom", "mass": "amu", "energy": "eV"}
# The metadata of a frame that belongs to the system and not to one image.
_SYSTEM_METADATA = ("units", "pbc", "lattice_vectors")


def _readcon():
    try:
        import readcon
    except ImportError as exc:
        raise ImportError(
            "CON bands require readcon>=0.27.3: pip install 'rginstanton[con]'"
        ) from exc
    return readcon


def _require_units(image, frame):
    declared = frame.metadata.get("units") or {}
    for quantity, unit in _UNITS.items():
        found = declared.get(quantity, unit)
        if found != unit:
            raise ValueError(f"image {image} has its {quantity} in {found}, not in {unit}")


def _moving_atoms(atoms):
    fixed = np.array([atom.fixed for atom in atoms], dtype=bool).reshape(-1, 3)
    partly = np.flatnonzero(fixed.any(axis=1) != fixed.all(axis=1))
    if partly.size:
        raise ValueError(
            f"atom {atoms[partly[0]].atom_id} is fixed along some axes only, "
            "and the solver moves whole atoms"
        )
    moving = np.flatnonzero(~fixed[:, 0])
    if not moving.size:
        raise ValueError("every atom of the band is fixed")
    return moving


@dataclass(frozen=True, eq=False)
class ConBand:
    """A band from CON frames, split into the atoms that move and those that are fixed.

    ``positions`` has one row per image with three coordinates for each moving
    atom, in Å and in the order of the first frame. ``atom_masses`` (amu) and
    ``atomic_numbers`` belong to those atoms. ``frozen_atomic_numbers`` and
    ``frozen_positions`` describe the fixed atoms, as ``lineb_solve`` takes them
    for a GPRidge model. ``moving`` holds the rows of the moving atoms in a frame.
    """

    frames: tuple
    moving: np.ndarray
    positions: np.ndarray
    atom_masses: np.ndarray
    atomic_numbers: tuple
    frozen_atomic_numbers: tuple
    frozen_positions: np.ndarray

    @classmethod
    def from_frames(cls, frames):
        """Take the frames of ``readcon.read_con`` or of a readcon-db trajectory.

        The images have to hold the same atoms, which their atom ids tell. An
        image that lists them in another order is put into that of the first. A
        fixed atom has one place in all images.
        """
        readcon = _readcon()
        frames = list(frames)
        readcon.check_atom_id_consistency(frames)
        frames = [frames[0], *(readcon.reorder_like(frames[0], frame) for frame in frames[1:])]
        for image, frame in enumerate(frames):
            _require_units(image, frame)
        atoms = list(frames[0].atoms)
        moving = _moving_atoms(atoms)
        frozen = np.setdiff1d(np.arange(len(atoms)), moving)
        places = np.stack([np.asarray(frame.xyz, dtype=np.float64) for frame in frames])
        for image, place in enumerate(places):
            if not np.array_equal(place[frozen], places[0][frozen]):
                raise ValueError(f"a fixed atom of image {image} is not where image 0 has it")
        numbers = [readcon.symbol_to_atomic_number(atom.symbol) for atom in atoms]
        return cls(
            frames=tuple(frames),
            moving=moving,
            positions=np.ascontiguousarray(places[:, moving].reshape(len(frames), -1)),
            atom_masses=np.array([atoms[row].mass for row in moving], dtype=np.float64),
            atomic_numbers=tuple(numbers[row] for row in moving),
            frozen_atomic_numbers=tuple(numbers[row] for row in frozen),
            frozen_positions=places[0][frozen].ravel(),
        )

    def _with_frozen(self, positions):
        """Rows of the moving atoms as ``(rows, atoms, 3)`` with the fixed atoms."""
        rows = np.asarray(positions, dtype=np.float64)
        width = 3 * self.moving.size
        if rows.ndim != 2 or rows.shape[1] != width:
            raise ValueError(f"positions must have shape (images, {width})")
        whole = np.repeat(np.asarray(self.frames[0].xyz, dtype=np.float64)[None], len(rows), axis=0)
        whole[:, self.moving] = rows.reshape(len(rows), -1, 3)
        return whole

    def surface(self, whole_surface):
        """The surface of the moving atoms, from the surface of all atoms.

        ``whole_surface`` takes rows with three coordinates for every atom of a
        frame and returns energies and gradients, as
        :func:`rginstanton.rgpot.rgpot_surface` does.
        """

        def evaluate(positions):
            whole = self._with_frozen(positions)
            energies, gradients = whole_surface(np.ascontiguousarray(whole.reshape(len(whole), -1)))
            gradients = np.asarray(gradients, dtype=np.float64).reshape(whole.shape)
            return energies, np.ascontiguousarray(gradients[:, self.moving].reshape(len(whole), -1))

        return evaluate

    def path_frames(self, positions, energies=None, gradients=None):
        """One frame per row of ``positions``, for ``readcon.write_con`` or a corpus.

        A frame has the cell, the fixed atoms, the masses and the atom ids of the
        band, and the number of its image as ``neb_bead``. ``energies`` (eV) and
        ``gradients`` (eV/Å, of the moving atoms) add the energy and the forces.
        A fixed atom gets no force.
        """
        readcon = _readcon()
        whole = self._with_frozen(positions)
        forces = np.zeros(whole.shape)
        if gradients is not None:
            forces[:, self.moving] = -np.asarray(gradients, dtype=np.float64).reshape(
                len(whole), self.moving.size, 3
            )
        if energies is not None and np.shape(energies) != (len(whole),):
            raise ValueError(f"energies must have shape ({len(whole)},)")
        first = self.frames[0]
        metadata = {key: first.metadata[key] for key in _SYSTEM_METADATA if key in first.metadata}
        frames = []
        for image, (place, force) in enumerate(zip(whole.tolist(), forces.tolist(), strict=True)):
            atoms = [
                readcon.Atom(
                    atom.symbol, *xyz, fixed=list(atom.fixed), atom_id=atom.atom_id, mass=atom.mass
                )
                for atom, xyz in zip(first.atoms, place, strict=True)
            ]
            if gradients is not None:
                for atom, pull in zip(atoms, force, strict=True):
                    atom.fx, atom.fy, atom.fz = pull
            frame = readcon.ConFrame(
                first.cell, first.angles, atoms, first.prebox_header, first.postbox_header, metadata
            )
            frame.set_neb_bead(image)
            if energies is not None:
                frame.set_energy(float(energies[image]))
            frames.append(frame)
        return frames
