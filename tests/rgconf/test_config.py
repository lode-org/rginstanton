"""Configuration integration with the installed rgconf binding."""
import json
import sys
import types

import numpy as np
import pytest

import rginstanton.config as config
from rginstanton import lineb_solve, lineb_solve_from_ini

_SETTINGS = """[Main]
job = lineb
[Lineb]
energy = 0.25
opt_tol = 0.01
perp_tol = 0.01
molecular = false
beads = 0
hbar = 1.0
boltzmann = 1.0
"""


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


def _capture(monkeypatch):
    captured = {}

    def solve(surface, positions, masses, **kwargs):
        captured["surface"] = surface
        captured["positions"] = positions
        captured["masses"] = masses
        captured["kwargs"] = kwargs
        return "solved"

    monkeypatch.setattr(config, "lineb_solve", solve)
    return captured


def _reject_solver(monkeypatch):
    def solve(*args, **kwargs):
        raise AssertionError("solver must not run")

    monkeypatch.setattr(config, "lineb_solve", solve)


def test_default_images_keeps_caller_band_object(monkeypatch):
    captured = _capture(monkeypatch)
    band = np.array([
        [0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0],
        [0.2, 0.0, 0.0],
        [3.0, 0.0, 0.0],
    ])
    assert lineb_solve_from_ini(None, band, np.ones(1), _SETTINGS) == "solved"
    assert captured["positions"] is band
    assert "images" not in captured["kwargs"]
    assert captured["kwargs"]["energy"] == 0.25
    assert "endpoint_kappa" not in captured["kwargs"]
    assert "image_hessian_step" not in captured["kwargs"]
    assert captured["kwargs"]["spring"] == 0.1
    assert captured["kwargs"]["beads"] == 0


def test_explicit_zero_images_keeps_nonuniform_band(monkeypatch):
    captured = _capture(monkeypatch)
    band = np.array([[0.0, 1.0, 0.0], [0.0, 1.0, 0.0], [4.0, 1.0, 0.0]])
    lineb_solve_from_ini(None, band, np.ones(1), _SETTINGS + "images = 0\n")
    assert captured["positions"] is band


def test_images_resamples_polyline_by_arc_length(monkeypatch):
    captured = _capture(monkeypatch)
    band = np.array([
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [1.0, 1.0, 0.0],
        [1.0, 1.0, 3.0],
    ])
    original = band.copy()
    lineb_solve_from_ini(None, band, np.ones(1), _SETTINGS + "images = 6\n")
    expected = np.array([
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [1.0, 1.0, 0.0],
        [1.0, 1.0, 1.0],
        [1.0, 1.0, 2.0],
        [1.0, 1.0, 3.0],
    ])
    np.testing.assert_allclose(captured["positions"], expected, atol=1e-12)
    assert captured["positions"].flags["C_CONTIGUOUS"]
    assert captured["positions"].dtype == np.float64
    np.testing.assert_array_equal(band, original)
    assert "images" not in captured["kwargs"]


def test_same_count_respaces_a_nonuniform_band(monkeypatch):
    captured = _capture(monkeypatch)
    band = np.array([[0.0], [0.0], [0.0], [3.0]])
    lineb_solve_from_ini(None, band, np.ones(1), _SETTINGS + "images = 4\n")
    np.testing.assert_allclose(
        captured["positions"], np.array([[0.0], [1.0], [2.0], [3.0]]), atol=1e-12,
    )


def test_straight_band_gets_equal_arc_chords(monkeypatch):
    captured = _capture(monkeypatch)
    band = np.array([[-2.0, 0.0, 1.0], [2.0, 4.0, 1.0]])
    lineb_solve_from_ini(None, band, np.ones(1), _SETTINGS + "images = 5\n")
    got = captured["positions"]
    np.testing.assert_allclose(got[0], band[0])
    np.testing.assert_allclose(got[-1], band[-1])
    chords = np.linalg.norm(np.diff(got, axis=0), axis=1)
    np.testing.assert_allclose(chords, np.full(4, chords[0]))


def test_zero_length_band_repeats_its_point(monkeypatch):
    captured = _capture(monkeypatch)
    band = np.array([[1.0, 2.0, 3.0], [1.0, 2.0, 3.0]])
    lineb_solve_from_ini(None, band, np.ones(1), _SETTINGS + "images = 4\n")
    np.testing.assert_allclose(captured["positions"], np.repeat(band[:1], 4, axis=0))


def test_zero_length_segment_does_not_shift_the_arc(monkeypatch):
    captured = _capture(monkeypatch)
    band = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 0.0, 2.0]])
    lineb_solve_from_ini(None, band, np.ones(1), _SETTINGS + "images = 4\n")
    expected = np.array([
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [1.0, 0.0, 1.0],
        [1.0, 0.0, 2.0],
    ])
    np.testing.assert_allclose(captured["positions"], expected, atol=1e-12)


@pytest.mark.parametrize("images", [1, 2])
def test_ini_images_of_one_or_two_raise_before_solver(images, monkeypatch):
    _reject_solver(monkeypatch)
    calls = []
    with pytest.raises(ValueError, match=r"1 or 2 is invalid"):
        lineb_solve_from_ini(
            None, np.zeros((4, 3)), np.ones(1), _SETTINGS + f"images = {images}\n",
            configure_cache=calls.append,
        )
    assert calls == []


@pytest.mark.parametrize("images", [1, 2, -1, -4, 2.5, True, float("nan"), float("inf")])
def test_keyword_images_out_of_range_raise(images, monkeypatch):
    _reject_solver(monkeypatch)
    with pytest.raises(ValueError):
        lineb_solve_from_ini(None, np.zeros((4, 3)), np.ones(1), _SETTINGS, images=images)


def test_keyword_images_beat_the_ini_count(monkeypatch):
    captured = _capture(monkeypatch)
    band = np.array([[0.0, 0.0, 0.0], [3.0, 0.0, 0.0]])
    lineb_solve_from_ini(
        None, band, np.ones(1), _SETTINGS + "images = 9\n", images=0,
    )
    assert captured["positions"] is band
    captured.clear()
    lineb_solve_from_ini(
        None, band, np.ones(1), _SETTINGS + "images = 0\n", images=3,
    )
    np.testing.assert_allclose(
        captured["positions"][:, 0], np.array([0.0, 1.5, 3.0]), atol=1e-12,
    )


@pytest.mark.parametrize(
    ("rows", "message"),
    [
        (1, "at least two images"),
        (0, "at least two images"),
    ],
)
def test_resample_rejects_a_short_band(rows, message, monkeypatch):
    _reject_solver(monkeypatch)
    band = np.zeros((rows, 3))
    with pytest.raises(ValueError, match=message):
        lineb_solve_from_ini(None, band, np.ones(1), _SETTINGS, images=4)


def test_resample_rejects_nonfinite_and_non_numeric_bands(monkeypatch):
    _reject_solver(monkeypatch)
    band = np.zeros((3, 3))
    band[1, 1] = np.nan
    with pytest.raises(ValueError, match="finite"):
        lineb_solve_from_ini(None, band, np.ones(1), _SETTINGS, images=4)
    with pytest.raises(ValueError, match="numeric band"):
        lineb_solve_from_ini(None, "not-a-band", np.ones(1), _SETTINGS, images=4)
    with pytest.raises(ValueError, match="shaped"):
        lineb_solve_from_ini(None, np.zeros(4), np.ones(1), _SETTINGS, images=4)


def test_negative_energy_from_ini_and_from_keywords_stays_valid(monkeypatch):
    captured = _capture(monkeypatch)
    text = _SETTINGS.replace("energy = 0.25", "energy = -0.4")
    lineb_solve_from_ini(None, np.zeros((3, 3)), np.ones(1), text)
    assert captured["kwargs"]["energy"] == -0.4
    lineb_solve_from_ini(None, np.zeros((3, 3)), np.ones(1), _SETTINGS, energy=-1.5)
    assert captured["kwargs"]["energy"] == -1.5
    lineb_solve_from_ini(None, np.zeros((3, 3)), np.ones(1), _SETTINGS, energy=-0.0)
    assert captured["kwargs"]["energy"] == 0.0


@pytest.mark.parametrize(
    "overrides",
    [
        {"energy": float("nan")},
        {"energy": float("inf")},
        {"energy": float("-inf")},
        {"energy": "0.25"},
        {"energy": True},
        {"opt_tol": -1e-9},
        {"opt_tol": float("nan")},
        {"perp_tol": float("inf")},
        {"spring": 0.0},
        {"spring": -0.1},
        {"endpoint_scale": 0.0},
        {"time_step": -1.0},
        {"max_move": -1e-12},
        {"turning_width": 0.0},
        {"turning_width": 1.0},
        {"turning_width": 1.5},
        {"turning_width": float("nan")},
        {"hbar": 0.0},
        {"boltzmann": -1.0},
        {"endpoint_kappa": -0.2},
        {"image_hessian_step": -0.01},
        {"beads": 1},
        {"beads": -1},
        {"beads": 1.5},
        {"beads": True},
        {"max_steps": 0},
        {"max_steps": -3},
        {"quadrature_pairs": 0},
        {"lbfgs_memory": 0},
        {"molecular": "false"},
        {"molecular": 0},
        {"method": "not-a-method"},
        {"method": ""},
        {"fire_variant": "other"},
        {"lbfgs_h0": 0.0},
        {"lbfgs_h0": float("inf")},
        {"lbfgs_h0": -0.2},
        {"lbfgs_h0": 0.2},
        {"lbfgs_h0": 0.2, "method": "fire2"},
        {"fire_variant": "guenole2020", "method": "lbfgs"},
        {"quickmin_adapt": True},
        {"quickmin_adapt": False, "method": "fire"},
        {"projected_verlet": True, "method": "lbfgs"},
        {"adjacent_alignment": True},
        {"relax_ring": 1},
        {"images": 1},
    ],
)
def test_overrides_that_are_nonfinite_or_out_of_range_skip_the_solver(overrides, monkeypatch):
    _reject_solver(monkeypatch)
    calls = []
    text = _SETTINGS + "result_cache = cache/dir\n"
    with pytest.raises(ValueError):
        lineb_solve_from_ini(
            None, np.zeros((4, 3)), np.ones(1), text,
            configure_cache=calls.append, **overrides,
        )
    assert calls == []


@pytest.mark.parametrize(
    ("overrides", "key", "expected"),
    [
        ({"opt_tol": 0.0}, "opt_tol", 0.0),
        ({"perp_tol": 0}, "perp_tol", 0.0),
        ({"max_move": 0.0}, "max_move", 0.0),
        ({"beads": 0}, "beads", 0),
        ({"beads": 2}, "beads", 2),
        ({"beads": 2.0}, "beads", 2),
        ({"max_steps": 1}, "max_steps", 1),
        ({"quadrature_pairs": 1}, "quadrature_pairs", 1),
        ({"endpoint_kappa": 0.0}, "endpoint_kappa", None),
        ({"endpoint_kappa": 0.25}, "endpoint_kappa", 0.25),
        ({"image_hessian_step": 0}, "image_hessian_step", None),
        ({"image_hessian_step": 0.01}, "image_hessian_step", 0.01),
        ({"spring": 0.4}, "spring", 0.4),
        ({"turning_width": 0.5}, "turning_width", 0.5),
        ({"method": " L-BFGS "}, "method", "lbfgs"),
        ({"method": "projected-verlet"}, "method", "projected_verlet"),
        ({"method": "barzilai-borwein"}, "method", "bb"),
        ({"fire_variant": "guenole2020"}, "fire_variant", "guenole2020"),
        ({"fire_variant": "default"}, "fire_variant", "rgmin"),
        ({"lbfgs_memory": 4, "lbfgs_h0": 0.2, "method": "lbfgs"}, "lbfgs_h0", 0.2),
        ({"quickmin_adapt": False, "method": "quickmin"}, "quickmin_adapt", False),
        ({"projected_verlet": True, "method": "fire2"}, "projected_verlet", True),
        ({"molecular": True, "adjacent_alignment": True}, "adjacent_alignment", True),
        ({"relax_ring": True}, "relax_ring", True),
        (
            {"interpolated_hessian": True, "image_hessian_step": 0.005},
            "image_hessian_step",
            0.005,
        ),
    ],
)
def test_valid_overrides_beat_ini_values(overrides, key, expected, monkeypatch):
    captured = _capture(monkeypatch)
    lineb_solve_from_ini(None, np.zeros((3, 3)), np.ones(1), _SETTINGS, **overrides)
    if expected is None:
        assert key not in captured["kwargs"]
    else:
        assert captured["kwargs"][key] == expected
    assert "images" not in captured["kwargs"]


@pytest.mark.parametrize(
    ("line", "overrides", "expected"),
    [
        ("", {}, None),
        ("", {"adjacent_alignment": None}, None),
        ("", {"adjacent_alignment": False}, False),
        ("adjacent_alignment = false\n", {}, False),
        ("adjacent_alignment = false\n", {"adjacent_alignment": None}, None),
        ("adjacent_alignment = true\n", {}, True),
    ],
)
def test_an_ini_without_an_alignment_takes_the_solver_default(line, overrides, expected, monkeypatch):
    captured = _capture(monkeypatch)
    published = []
    publish = config._publish

    def keep(fields, options, count):
        publish(fields, options, count)
        published.append(fields["lineb.adjacentAlignment"])

    monkeypatch.setattr(config, "_publish", keep)
    text = _SETTINGS.replace("molecular = false\n", "molecular = true\n" + line)
    lineb_solve_from_ini(None, np.zeros((3, 6)), np.ones(2), text, **overrides)
    assert captured["kwargs"].get("adjacent_alignment") is expected
    assert published == [expected is not False]


def test_keyword_energy_beats_ini_before_solver(monkeypatch):
    captured = _capture(monkeypatch)
    lineb_solve_from_ini(None, np.zeros((3, 3)), np.ones(1), _SETTINGS, energy=-2.0)
    assert captured["kwargs"]["energy"] == -2.0
    assert captured["kwargs"]["opt_tol"] == 0.01


def test_unknown_keyword_is_a_type_error(monkeypatch):
    _reject_solver(monkeypatch)
    with pytest.raises(TypeError, match="unexpected LI-NEB setting"):
        lineb_solve_from_ini(
            None, np.zeros((3, 3)), np.ones(1), _SETTINGS, not_a_setting=1,
        )


def test_numpy_scalars_are_accepted(monkeypatch):
    captured = _capture(monkeypatch)
    lineb_solve_from_ini(
        None, np.zeros((3, 3)), np.ones(1), _SETTINGS,
        energy=np.float64(-0.5), beads=np.int64(4), images=np.int64(0),
    )
    assert captured["positions"].shape == (3, 3)
    assert captured["kwargs"]["energy"] == -0.5
    assert captured["kwargs"]["beads"] == 4


def test_cache_runs_after_validation_and_before_the_solver(monkeypatch):
    order = []

    def solve(*args, **kwargs):
        order.append("solve")
        return "solved"

    monkeypatch.setattr(config, "lineb_solve", solve)
    text = _SETTINGS + "result_cache = directory with spaces/cache=1\n"
    lineb_solve_from_ini(
        None, np.zeros((3, 3)), np.ones(1), text, configure_cache=order.append,
    )
    assert order == ["directory with spaces/cache=1", "solve"]


def test_empty_cache_override_suppresses_the_ini_cache(monkeypatch):
    captured = _capture(monkeypatch)
    calls = []
    text = _SETTINGS + "result_cache = keep/me\n"
    lineb_solve_from_ini(
        None, np.zeros((3, 3)), np.ones(1), text,
        configure_cache=calls.append, result_cache="",
    )
    assert calls == []
    assert captured["kwargs"]["energy"] == 0.25


def test_cache_override_replaces_the_ini_path(monkeypatch):
    _capture(monkeypatch)
    calls = []
    text = _SETTINGS + "result_cache = old/path\n"
    lineb_solve_from_ini(
        None, np.zeros((3, 3)), np.ones(1), text,
        configure_cache=calls.append, result_cache="new/path",
    )
    assert calls == ["new/path"]


def test_non_string_cache_is_rejected(monkeypatch):
    _reject_solver(monkeypatch)
    with pytest.raises(ValueError, match="result_cache"):
        lineb_solve_from_ini(
            None, np.zeros((3, 3)), np.ones(1), _SETTINGS, result_cache=3,
        )


def test_missing_cache_callback_still_raises(monkeypatch):
    _reject_solver(monkeypatch)
    text = _SETTINGS + "result_cache = somewhere\n"
    with pytest.raises(ValueError, match="configure_cache"):
        lineb_solve_from_ini(None, np.zeros((3, 3)), np.ones(1), text)


def test_gpridge_json_stores_plain_overrides(monkeypatch):
    captured = _capture(monkeypatch)
    band = np.array([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0]])
    lineb_solve_from_ini(
        None, band, np.ones(1), _SETTINGS,
        search_model="gpridge", energy=np.float64(-0.2), images=np.int64(3),
        endpoint_kappa=np.int64(0),
    )
    payload = json.loads(captured["kwargs"]["resolved_fields_json"])
    assert payload["lineb.energyEv"] == -0.2
    assert type(payload["lineb.energyEv"]) is float
    assert payload["lineb.images"] == 3
    assert type(payload["lineb.images"]) is int
    assert payload["lineb.endpointKappa"] == 0.0
    np.testing.assert_allclose(captured["positions"][:, 0], [0.0, 1.0, 2.0])


def test_unset_optional_keywords_are_omitted(monkeypatch):
    captured = _capture(monkeypatch)
    lineb_solve_from_ini(
        None, np.zeros((3, 3)), np.ones(1), _SETTINGS,
        method=None, fire_variant=None, lbfgs_h0=None, quickmin_adapt=None,
    )
    for key in ("method", "fire_variant", "lbfgs_h0", "quickmin_adapt"):
        assert key not in captured["kwargs"]


def test_none_is_rejected_for_a_required_number(monkeypatch):
    _reject_solver(monkeypatch)
    with pytest.raises(ValueError, match="spring must be set"):
        lineb_solve_from_ini(None, np.zeros((3, 3)), np.ones(1), _SETTINGS, spring=None)


def test_gpridge_json_receives_keyword_overrides(monkeypatch):
    captured = _capture(monkeypatch)
    band = np.array([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0]])
    lineb_solve_from_ini(
        None, band, np.ones(1), _SETTINGS,
        search_model="gpridge", energy=-0.2, images=3,
        atomic_numbers=(1,), frozen_atomic_numbers=(6,), frozen_positions=(1.0, 0.0, 0.0),
    )
    payload = json.loads(captured["kwargs"]["resolved_fields_json"])
    assert payload["lineb.searchModel"] == "gpridge"
    assert payload["lineb.energyEv"] == -0.2
    assert payload["lineb.images"] == 3
    assert captured["kwargs"]["energy"] == -0.2
    assert captured["kwargs"]["atomic_numbers"] == (1,)
    assert captured["kwargs"]["frozen_atomic_numbers"] == (6,)
    assert captured["kwargs"]["frozen_positions"] == (1.0, 0.0, 0.0)
    np.testing.assert_allclose(captured["positions"][:, 0], [0.0, 1.0, 2.0])


def test_unknown_search_model_raises(monkeypatch):
    _reject_solver(monkeypatch)
    with pytest.raises(ValueError, match="unknown LI search model"):
        lineb_solve_from_ini(
            None, np.zeros((3, 3)), np.ones(1), _SETTINGS, search_model="nope",
        )


def test_keyword_can_supply_a_missing_required_value(monkeypatch):
    captured = _capture(monkeypatch)

    def resolve(profile, text, path):
        return {
            "lineb.optTolSqrtEv": 0.01,
            "lineb.perpTolSqrtEv": 0.01,
            "lineb.hbar": 1.0,
            "lineb.boltzmann": 1.0,
            "lineb.images": 0,
            "lineb.searchModel": "direct",
        }

    _install_fake_rgconf(monkeypatch, resolve)
    lineb_solve_from_ini(None, np.zeros((3, 3)), np.ones(1), _SETTINGS, energy=-3.0)
    assert captured["kwargs"]["energy"] == -3.0


def test_missing_required_field_raises(monkeypatch):
    _reject_solver(monkeypatch)

    def resolve(profile, text, path):
        return {
            "lineb.optTolSqrtEv": 0.01,
            "lineb.perpTolSqrtEv": 0.01,
            "lineb.hbar": 1.0,
            "lineb.boltzmann": 1.0,
        }

    _install_fake_rgconf(monkeypatch, resolve)
    with pytest.raises(ValueError, match="missing energy"):
        lineb_solve_from_ini(None, np.zeros((3, 3)), np.ones(1), _SETTINGS)


def test_non_mapping_profile_raises(monkeypatch):
    _reject_solver(monkeypatch)
    _install_fake_rgconf(monkeypatch, lambda profile, text, path: ["nope"])
    with pytest.raises(ValueError, match="mapping"):
        lineb_solve_from_ini(None, np.zeros((3, 3)), np.ones(1), _SETTINGS)


@pytest.mark.parametrize(
    "installed",
    ["0.6.0", "0.6", "0.6.0.post1", "0.6.1", "0.10.0", "1.0.0", "1.0.0a1", "2.0.0"],
)
def test_installed_rgconf_at_least_0_6_0_is_accepted(installed, monkeypatch):
    captured = _capture(monkeypatch)
    monkeypatch.setattr(config, "_package_version", lambda name: installed)
    assert lineb_solve_from_ini(None, np.zeros((3, 3)), np.ones(1), _SETTINGS) == "solved"
    assert captured["kwargs"]["energy"] == 0.25


@pytest.mark.parametrize(
    "installed",
    [
        "0.5.0", "0.5.9", "0.6.0rc1", "0.6.0a1", "0.6.0b1", "0.6.0.dev1",
        "0.6.0-rc.1", "0", "0.0.9", "0.6.0preview1",
    ],
)
def test_installed_rgconf_below_0_6_0_is_rejected(installed, monkeypatch):
    _reject_solver(monkeypatch)
    monkeypatch.setattr(config, "_package_version", lambda name: installed)
    with pytest.raises(RuntimeError, match=r"rgconf>=0\.6\.0"):
        lineb_solve_from_ini(None, np.zeros((3, 3)), np.ones(1), _SETTINGS)


@pytest.mark.parametrize("installed", ["", "   ", "not-a-version", None])
def test_unreadable_version_text_is_rejected(installed, monkeypatch):
    _reject_solver(monkeypatch)
    monkeypatch.setattr(config, "_package_version", lambda name: installed)
    with pytest.raises(RuntimeError):
        lineb_solve_from_ini(None, np.zeros((3, 3)), np.ones(1), _SETTINGS)


def test_missing_distribution_metadata_is_rejected(monkeypatch):
    _reject_solver(monkeypatch)

    def missing(name):
        raise config.PackageNotFoundError(name)

    monkeypatch.setattr(config, "_package_version", missing)
    with pytest.raises(RuntimeError, match="could not be read"):
        lineb_solve_from_ini(None, np.zeros((3, 3)), np.ones(1), _SETTINGS)


def test_missing_rgconf_import_names_the_minimum(monkeypatch):
    _reject_solver(monkeypatch)
    real_import = __import__

    def blocked(name, *args, **kwargs):
        if name == "rgconf":
            raise ImportError("no module")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr("builtins.__import__", blocked)
    with pytest.raises(ImportError, match=r"rgconf>=0\.6\.0"):
        lineb_solve_from_ini(None, np.zeros((3, 3)), np.ones(1), _SETTINGS)


def test_missing_resolver_attribute_names_the_minimum(monkeypatch):
    _reject_solver(monkeypatch)
    fake = types.ModuleType("rgconf")
    monkeypatch.setitem(sys.modules, "rgconf", fake)
    monkeypatch.setattr(config, "_package_version", lambda name: "0.6.0")
    with pytest.raises(RuntimeError, match=r"resolve_lineb_ini_fields is missing"):
        lineb_solve_from_ini(None, np.zeros((3, 3)), np.ones(1), _SETTINGS)


def test_return_orbit_and_batch_surface_are_forwarded(monkeypatch):
    captured = _capture(monkeypatch)
    sentinel = object()
    lineb_solve_from_ini(
        sentinel, np.zeros((3, 3)), np.ones(1), _SETTINGS,
        return_orbit=True, batch_surface=True,
    )
    assert captured["surface"] is sentinel
    assert captured["kwargs"]["return_orbit"] is True
    assert captured["kwargs"]["batch_surface"] is True


def _install_fake_rgconf(monkeypatch, resolve):
    fake = types.ModuleType("rgconf")
    fake.resolve_lineb_ini_fields = resolve
    monkeypatch.setitem(sys.modules, "rgconf", fake)
    monkeypatch.setattr(config, "_package_version", lambda name: "0.6.0")


def test_version_key_rejects_blank_and_accepts_post():
    assert config._version_key("0.6.0") == (0, 6, 0, 1)
    assert config._version_key("0.6.0.post1") >= config._MIN_RGCONF
    assert config._version_key("0.6.0rc1") < config._MIN_RGCONF
    with pytest.raises(RuntimeError):
        config._version_key("   ")
