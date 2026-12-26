"""Bands in CON files and readcon-db corpora, with the installed bindings."""
import numpy as np
import pytest
import readcon
from readcon_db import ArchiveReader, ConCorpus

from rginstanton import lineb_solve
from rginstanton.con import ConBand

_CELL = ([12.0, 13.0, 14.0], [90.0, 90.0, 90.0])
_HEADER = (["a seed band", "second line"], ["third line", "fourth line"])
_SLAB = np.array([[1.0, 1.0, 1.0], [2.5, 1.0, 1.0]])
# Where sech^2 is 1/4, half of which keeps the seed above that energy.
_TURN = np.arccosh(2.0)


def _frame(places, *, order=None, fixed=(True, True, False), metadata=None):
    """Two copper atoms and one hydrogen atom. ``order`` lists the atom ids."""
    symbols, masses = ("Cu", "Cu", "H"), (63.546, 63.546, 1.008)
    atoms = [
        readcon.Atom(symbols[row], *places[row].tolist(), fixed=[fixed[row]] * 3,
                     atom_id=row, mass=masses[row])
        for row in (order or range(3))
    ]
    return readcon.ConFrame(*_CELL, atoms, *_HEADER, metadata)


def _seed(images=9):
    """Hydrogen on a line across the barrier of :func:`_barrier`."""
    places = np.zeros((images, 3, 3))
    places[:, :2] = _SLAB
    places[:, 2] = [5.0, 6.0, 7.0]
    places[:, 2, 0] += np.linspace(-0.5 * _TURN, 0.5 * _TURN, images)
    return places


def _barrier(positions):
    """sech^2 of x for the hydrogen atom, with forces on the copper atoms as well."""
    x = positions.reshape(len(positions), 3, 3)[:, 2, 0] - 5.0
    energies = 1.0 / np.cosh(x) ** 2
    gradients = np.full(positions.shape, 0.25)
    gradients[:, 6:] = 0.0
    gradients[:, 6] = -2.0 * energies * np.tanh(x)
    return energies, gradients


def _written(tmp_path, frames, name="seed.con"):
    path = tmp_path / name
    readcon.write_con(str(path), frames)
    return readcon.read_con(str(path))


def test_a_band_is_split_into_moving_and_fixed_atoms(tmp_path):
    places = _seed()
    band = ConBand.from_frames(_written(tmp_path, [_frame(place) for place in places]))
    np.testing.assert_array_equal(band.positions, places[:, 2])
    np.testing.assert_array_equal(band.moving, [2])
    np.testing.assert_array_equal(band.atom_masses, [1.008])
    assert band.atomic_numbers == (1,)
    assert band.frozen_atomic_numbers == (29, 29)
    np.testing.assert_array_equal(band.frozen_positions, _SLAB.ravel())


def test_the_atom_ids_match_images_that_list_the_atoms_in_another_order():
    places = _seed(images=3)
    frames = [_frame(places[0]), _frame(places[1], order=(1, 0, 2)), _frame(places[2])]
    band = ConBand.from_frames(frames)
    np.testing.assert_array_equal(band.positions, places[:, 2])
    np.testing.assert_array_equal(np.asarray(band.frames[1].xyz), places[1])


def test_the_surface_of_the_moving_atoms_leaves_out_the_forces_on_the_others():
    places = _seed(images=4)
    band = ConBand.from_frames([_frame(place) for place in places])
    seen = []

    def whole(rows):
        seen.append(rows.copy())
        return _barrier(rows)

    energies, gradients = band.surface(whole)(band.positions)
    np.testing.assert_array_equal(seen[0], places.reshape(4, -1))
    expected_energies, expected_gradients = _barrier(places.reshape(4, -1))
    np.testing.assert_array_equal(energies, expected_energies)
    np.testing.assert_array_equal(gradients, expected_gradients[:, 6:])


def test_an_optimized_path_goes_into_a_file_and_a_corpus(tmp_path):
    band = ConBand.from_frames(
        _written(tmp_path, [_frame(place, metadata={"energy": 9.0}) for place in _seed()])
    )
    surface = band.surface(_barrier)
    path = lineb_solve(
        surface, band.positions, band.atom_masses, 0.25, 1e-3, 1e-3, batch_surface=True
    )
    images = np.asarray(path.positions)
    assert not np.array_equal(images, band.positions)
    energies, gradients = surface(images)
    frames = band.path_frames(images, energies, gradients)

    corpus = ConCorpus(str(tmp_path / "paths.db"))
    corpus.append_trajectory_frames(1, frames, source="lineb")
    corpus.set_trajectory_metadata(1, {"action": path.action})
    # One program holds a corpus open once, so the writer goes before the reader.
    del corpus
    with ArchiveReader(str(tmp_path / "paths.db")) as reader:
        assert reader.trajectory_metadata(1) == {"action": path.action}
        stored = [reader.frame(1, image) for image in range(reader.n_frames(1))]

    for found in (_written(tmp_path, frames, "path.con"), stored):
        again = ConBand.from_frames(found)
        np.testing.assert_array_equal(again.positions, images)
        np.testing.assert_array_equal(again.frozen_positions, band.frozen_positions)
        np.testing.assert_array_equal(again.atom_masses, band.atom_masses)
        assert [frame.neb_bead for frame in found] == list(range(len(images)))
        assert [frame.energy for frame in found] == energies.tolist()
        for frame, gradient in zip(found, gradients, strict=True):
            forces = np.asarray(frame.forces_array())
            np.testing.assert_array_equal(forces[:2], np.zeros((2, 3)))
            np.testing.assert_array_equal(forces[2], -gradient)
        assert list(found[0].cell) == _CELL[0]


def test_a_path_without_measurements_has_none_of_the_seed():
    band = ConBand.from_frames([_frame(_seed(images=3)[0], metadata={"energy": 9.0})])
    (frame,) = band.path_frames(band.positions)
    assert frame.energy is None
    assert frame.forces_array() is None


@pytest.mark.parametrize(
    ("frames", "message"),
    [
        ([], "."),
        ([_frame(_seed()[0], fixed=(True, True, True))], "every atom"),
        ([_frame(_seed()[0], metadata={"units": {"length": "bohr", "energy": "eV"}})],
         "image 0 has its length in bohr"),
        ([_frame(_seed()[0]), _frame(_seed()[1] + 0.5)], "a fixed atom of image 1"),
        ([_frame(_seed()[0]), _frame(_seed()[1], fixed=(True, False, False))], "."),
    ],
)
def test_a_band_that_the_solver_cannot_move_is_refused(frames, message):
    with pytest.raises(ValueError, match=message):
        ConBand.from_frames(frames)


def test_an_atom_that_is_fixed_along_one_axis_is_refused():
    frame = _frame(_seed()[0])
    frame.atoms[2].fixed = [False, True, False]
    with pytest.raises(ValueError, match="atom 2 is fixed along some axes only"):
        ConBand.from_frames([frame])


def test_rows_of_another_width_are_refused():
    band = ConBand.from_frames([_frame(_seed()[0])])
    with pytest.raises(ValueError, match=r"positions must have shape \(images, 3\)"):
        band.path_frames(np.zeros((2, 9)))
    with pytest.raises(ValueError, match=r"energies must have shape \(1,\)"):
        band.path_frames(band.positions, energies=np.zeros(2))
