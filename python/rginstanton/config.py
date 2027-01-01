"""Run a callback-backed instanton calculation with an rgconf profile."""
import json
import math
from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as _package_version

import numpy as np

from ._core import lineb_solve

_OPTIONS = {
    "energyEv": "energy", "optTolSqrtEv": "opt_tol", "perpTolSqrtEv": "perp_tol",
    "molecular": "molecular", "maxSteps": "max_steps", "beads": "beads",
    "spring": "spring", "endpointScale": "endpoint_scale", "timeStep": "time_step",
    "maxMove": "max_move", "turningWidth": "turning_width", "hbar": "hbar",
    "boltzmann": "boltzmann", "quadraturePairs": "quadrature_pairs",
    "endpointKappa": "endpoint_kappa", "linearSeed": "linear_seed",
    "endpointConvergence": "endpoint_convergence", "projectedVerlet": "projected_verlet",
    "interpolatedForceClock": "interpolated_force_clock",
    "interpolatedHessian": "interpolated_hessian", "imageHessianStep": "image_hessian_step",
    "adjacentAlignment": "adjacent_alignment", "relaxRing": "relax_ring",
    "method": "method", "lbfgsMemory": "lbfgs_memory", "lbfgsH0": "lbfgs_h0",
    "fireVariant": "fire_variant", "quickminAdapt": "quickmin_adapt",
}
_SOLVER_OPTIONS = set(_OPTIONS.values())
_FIELD_BY_OPTION = {option: field for field, option in _OPTIONS.items()}
_EXTRA_FIELDS = {
    "images": "images",
    "search_model": "searchModel",
    "result_cache": "resultCache",
}
_REQUIRED = ("energy", "opt_tol", "perp_tol", "hbar", "boltzmann")
_POSITIVE = ("spring", "endpoint_scale", "time_step", "hbar", "boltzmann")
_NON_NEGATIVE = ("opt_tol", "perp_tol", "max_move")
_BOOLEANS = (
    "molecular", "linear_seed", "endpoint_convergence", "projected_verlet",
    "interpolated_force_clock", "interpolated_hessian", "adjacent_alignment",
    "relax_ring",
)
_MIN_RGCONF = (0, 6, 0, 1)
_METHODS = {
    "fire2": "fire2", "fire": "fire", "lbfgs": "lbfgs", "l_bfgs": "lbfgs",
    "bb": "bb", "barzilai_borwein": "bb", "quickmin": "quickmin",
    "quick_min": "quickmin", "ode12r": "ode12r", "projected_verlet": "projected_verlet",
}
_FIRE_VARIANTS = {
    "rgmin": "rgmin", "default": "rgmin",
    "guenole2020": "guenole2020", "guenole_2020": "guenole2020",
}
# None is the solver default for these arguments. Every other None is rejected.
_OPTIONAL_NONE = {
    "adjacent_alignment", "endpoint_kappa", "image_hessian_step", "lbfgs_h0", "method",
    "quickmin_adapt", "fire_variant",
}
# lineb.images is intentionally absent from _OPTIONS: it resamples the caller
# band and is not a lineb_solve argument. 0 keeps that band.


def _version_key(text):
    if not isinstance(text, str) or not text.strip():
        raise RuntimeError("rgconf version is missing")
    raw = text.strip().split("+", 1)[0].strip()
    prerelease = False
    release = []
    for piece in raw.replace("-", ".").split("."):
        if piece == "":
            continue
        if len(release) >= 3:
            token = piece.lower()
            if token.startswith("post") or token.isdigit():
                continue
            prerelease = True
            continue
        index = 0
        while index < len(piece) and piece[index].isdigit():
            index += 1
        digits, rest = piece[:index], piece[index:]
        if not digits:
            prerelease = True
            continue
        release.append(int(digits))
        if rest and not rest.lower().startswith("post"):
            prerelease = True
    if not release:
        raise RuntimeError(f"rgconf version {text!r} is not a release number")
    while len(release) < 3:
        release.append(0)
    return (release[0], release[1], release[2], 0 if prerelease else 1)


def _require_rgconf_version(installed):
    if _version_key(installed) < _MIN_RGCONF:
        raise RuntimeError(
            f"LI-NEB INI profiles require rgconf>=0.6.0, found {installed}"
        )


def _load_rgconf():
    try:
        import rgconf
    except ImportError as exc:
        raise ImportError(
            "LI-NEB INI profiles require rgconf>=0.6.0"
        ) from exc
    if not hasattr(rgconf, "resolve_lineb_ini_fields"):
        raise RuntimeError(
            "rgconf.resolve_lineb_ini_fields is missing; install rgconf>=0.6.0"
        )
    try:
        installed = _package_version("rgconf")
    except PackageNotFoundError as exc:
        raise RuntimeError(
            "rgconf>=0.6.0 is required but its installed version could not be read"
        ) from exc
    _require_rgconf_version(installed)
    return rgconf


def _is_bool(value):
    return isinstance(value, bool) or type(value).__name__ == "bool_"


def _scalar(value):
    if isinstance(value, (str, bytes, list, tuple, dict)):
        return value
    item = getattr(value, "item", None)
    if item is None:
        return value
    try:
        return item()
    except (AttributeError, TypeError, ValueError):
        return value


def _as_float(name, value):
    value = _scalar(value)
    if _is_bool(value) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite")
    return number


def _as_int(name, value):
    value = _scalar(value)
    if _is_bool(value):
        raise ValueError(f"{name} must be an integer")
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        if not math.isfinite(value) or not value.is_integer():
            raise ValueError(f"{name} must be a finite integer")
        return int(value)
    raise ValueError(f"{name} must be an integer")


def _as_bool(name, value):
    value = _scalar(value)
    if _is_bool(value):
        return bool(value)
    raise ValueError(f"{name} must be a boolean")


def _token(value, name):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a known name")
    return value.strip().lower().replace("-", "_").replace(" ", "_")


def _image_count(value):
    if value is None:
        value = 0
    count = _as_int("lineb.images", value)
    if count == 0 or count >= 3:
        return count
    raise ValueError(
        "lineb.images must be 0 to keep the caller band or at least 3 to "
        "resample it by arc length (1 or 2 is invalid)"
    )


def _resample_band(positions, count):
    try:
        band = np.asarray(positions, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError("positions must be a numeric band of images") from exc
    if band.ndim != 2 or band.shape[1] < 1:
        raise ValueError("positions must be shaped (n_images, 3 * n_atoms)")
    rows = int(band.shape[0])
    if rows < 2:
        raise ValueError("arc-length resampling needs at least two images")
    if not np.isfinite(band).all():
        raise ValueError("positions must be finite before arc-length resampling")
    deltas = np.diff(band, axis=0)
    lengths = np.sqrt(np.sum(deltas * deltas, axis=1))
    total = float(lengths.sum())
    if total == 0.0:
        return np.ascontiguousarray(np.repeat(band[:1], count, axis=0))
    cumulative = np.concatenate((
        np.zeros(1, dtype=np.float64), np.cumsum(lengths),
    ))
    targets = np.linspace(0.0, total, count)
    index = np.searchsorted(cumulative, targets, side="right") - 1
    index = np.clip(index, 0, rows - 2)
    span = lengths[index]
    alpha = np.zeros(count, dtype=np.float64)
    positive = span > 0.0
    alpha[positive] = (targets[positive] - cumulative[index[positive]]) / span[positive]
    np.clip(alpha, 0.0, 1.0, out=alpha)
    out = band[index] + alpha[:, None] * deltas[index]
    out[0] = band[0]
    out[-1] = band[-1]
    return np.ascontiguousarray(out, dtype=np.float64)


def _is_default(rgconf, profile, text, path, field):
    """Whether the profile filled the field in because the INI leaves it out."""
    fields = rgconf.resolve_ini_detailed(profile, text, path)["fields"]
    return fields.get(field, {}).get("status") == "defaultValue"


def _apply_overrides(fields, options, overrides):
    unknown = [key for key in overrides if key not in _SOLVER_OPTIONS and key not in _EXTRA_FIELDS]
    if unknown:
        raise TypeError(
            "unexpected LI-NEB setting(s): " + ", ".join(sorted(unknown))
        )
    for key, value in overrides.items():
        if key in _FIELD_BY_OPTION:
            fields["lineb." + _FIELD_BY_OPTION[key]] = value
            options[key] = value
        else:
            fields["lineb." + _EXTRA_FIELDS[key]] = value


def _validate_options(options):
    if "energy" in options and options["energy"] is not None:
        options["energy"] = _as_float("energy", options["energy"])
    for name in _POSITIVE:
        if name in options and options[name] is not None:
            number = _as_float(name, options[name])
            if number <= 0.0:
                raise ValueError(f"{name} must be finite and positive")
            options[name] = number
    for name in _NON_NEGATIVE:
        if name in options and options[name] is not None:
            number = _as_float(name, options[name])
            if number < 0.0:
                raise ValueError(f"{name} must be finite and non-negative")
            options[name] = number
    if "turning_width" in options and options["turning_width"] is not None:
        number = _as_float("turning_width", options["turning_width"])
        if not 0.0 < number < 1.0:
            raise ValueError("turning_width must be finite and strictly between 0 and 1")
        options["turning_width"] = number
    for name in ("endpoint_kappa", "image_hessian_step"):
        if name not in options or options[name] is None:
            continue
        number = _as_float(name, options[name])
        if number == 0.0:
            options[name] = None
        elif number < 0.0:
            raise ValueError(f"{name} must be finite and positive")
        else:
            options[name] = number
    for name in _BOOLEANS:
        if name in options and options[name] is not None:
            options[name] = _as_bool(name, options[name])
    if "max_steps" in options and options["max_steps"] is not None:
        steps = _as_int("max_steps", options["max_steps"])
        if steps < 1:
            raise ValueError("max_steps must be positive")
        options["max_steps"] = steps
    if "beads" in options and options["beads"] is not None:
        beads = _as_int("beads", options["beads"])
        if beads < 0 or beads == 1:
            raise ValueError("beads must be zero or at least two")
        options["beads"] = beads
    if "quadrature_pairs" in options and options["quadrature_pairs"] is not None:
        pairs = _as_int("quadrature_pairs", options["quadrature_pairs"])
        if pairs < 1:
            raise ValueError("quadrature_pairs must be at least one")
        options["quadrature_pairs"] = pairs
    if "lbfgs_memory" in options and options["lbfgs_memory"] is not None:
        memory = _as_int("lbfgs_memory", options["lbfgs_memory"])
        if memory < 1:
            raise ValueError("lbfgs_memory must be at least one")
        options["lbfgs_memory"] = memory
    method_name = "fire2"
    if "method" in options and options["method"] is not None:
        token = _token(options["method"], "method")
        if token not in _METHODS:
            raise ValueError(
                f"unknown LI-NEB method: {options['method']} "
                "(expected fire2, fire, lbfgs, bb, quickmin, ode12r, or projected_verlet)"
            )
        method_name = _METHODS[token]
        options["method"] = method_name
    projected = bool(options.get("projected_verlet", False))
    if projected and method_name not in ("fire2", "projected_verlet"):
        raise ValueError(
            "projected_verlet cannot be combined with a different optimizer method"
        )
    if "lbfgs_h0" in options and options["lbfgs_h0"] is not None:
        scale = _as_float("lbfgs_h0", options["lbfgs_h0"])
        if scale <= 0.0:
            raise ValueError("lbfgs_h0 must be finite and positive")
        if method_name != "lbfgs" or projected:
            raise ValueError("lbfgs_h0 requires method lbfgs without projected_verlet")
        options["lbfgs_h0"] = scale
    if "fire_variant" in options and options["fire_variant"] is not None:
        token = _token(options["fire_variant"], "fire_variant")
        if token not in _FIRE_VARIANTS:
            raise ValueError(
                f"unknown FIRE variant: {options['fire_variant']} "
                "(expected rgmin or guenole2020)"
            )
        variant = _FIRE_VARIANTS[token]
        options["fire_variant"] = variant
        if variant != "rgmin" and (method_name not in ("fire", "fire2") or projected):
            raise ValueError(
                "fire_variant requires method fire or fire2 without projected_verlet"
            )
    if "quickmin_adapt" in options and options["quickmin_adapt"] is not None:
        adapt = _as_bool("quickmin_adapt", options["quickmin_adapt"])
        if method_name != "quickmin" or projected:
            raise ValueError(
                "quickmin_adapt requires method quickmin without projected_verlet"
            )
        options["quickmin_adapt"] = adapt
    if options.get("adjacent_alignment") and not options.get("molecular", False):
        raise ValueError("adjacent_alignment requires molecular=True")
    if (
        options.get("image_hessian_step") is not None
        and not options.get("interpolated_hessian", False)
    ):
        raise ValueError("image_hessian_step requires interpolated_hessian")


def _drop_unset(options):
    for key, value in list(options.items()):
        if value is None:
            if key not in _OPTIONAL_NONE:
                raise ValueError(f"{key} must be set")
            del options[key]


def _publish(fields, options, count):
    """Store plain validated values so a GPRidge snapshot matches the solver call."""
    for option, field in _FIELD_BY_OPTION.items():
        if option not in options:
            continue
        value = options[option]
        if value is None:
            if option in ("endpoint_kappa", "image_hessian_step"):
                fields["lineb." + field] = 0.0
            elif option == "adjacent_alignment":
                fields["lineb." + field] = bool(options.get("molecular", False))
            continue
        fields["lineb." + field] = value
    fields["lineb.images"] = int(count)


def _search_model(fields):
    model = fields.get("lineb.searchModel", "direct")
    if model is None or model == "":
        return "direct"
    if not isinstance(model, str):
        raise ValueError(f"unknown LI search model {model}")  # noqa: TRY004
    return model


def _cache_path(fields):
    cache = fields.get("lineb.resultCache")
    if cache is None or cache == "":
        return None
    if not isinstance(cache, str):
        raise ValueError("result_cache must be a path string")  # noqa: TRY004
    return cache


def lineb_solve_from_ini(surface, positions, atom_masses, text, *, profile="eonLegacyIni",
                         path="stdin.ini", return_orbit=False, batch_surface=False,
                         configure_cache=None, atomic_numbers=(), frozen_atomic_numbers=(),
                         frozen_positions=(), **overrides):
    """Solve with the geometry provided by the caller and settings from rgconf.

    The profile supplies physical hbar and Boltzmann constants. Pass the
    provider's cache configurator when the profile requests a native cache.
    Keyword arguments override resolved INI values and are checked before the
    solver runs. A negative tunneling energy stays valid. images of 0 keeps
    the caller band. images of 3 or more resamples that band by arc length.
    images of 1 or 2 raises ValueError. An INI without adjacent_alignment
    takes the default of lineb_solve, not that of the profile.
    """
    rgconf = _load_rgconf()
    fields = rgconf.resolve_lineb_ini_fields(profile, text, path)
    if not isinstance(fields, dict):
        raise ValueError("resolved LI-NEB profile must be a mapping")  # noqa: TRY004
    options = {option: fields["lineb." + field] for field, option in _OPTIONS.items()
               if "lineb." + field in fields and fields["lineb." + field] is not None}
    if "adjacent_alignment" in options and _is_default(
        rgconf, profile, text, path, "lineb.adjacentAlignment"
    ):
        options["adjacent_alignment"] = None
    _apply_overrides(fields, options, overrides)
    for key in _REQUIRED:
        if key not in options or options[key] is None:
            raise ValueError(f"resolved LI-NEB profile is missing {key}")
    _validate_options(options)
    model = _search_model(fields)
    cache = _cache_path(fields)
    count = _image_count(fields.get("lineb.images", 0))
    _publish(fields, options, count)
    _drop_unset(options)
    if count >= 3:
        positions = _resample_band(positions, count)
    if model == "gpridge":
        options.update(
            resolved_fields_json=json.dumps(fields, allow_nan=False),
            atomic_numbers=atomic_numbers,
            frozen_atomic_numbers=frozen_atomic_numbers,
            frozen_positions=frozen_positions,
        )
    elif model != "direct":
        raise ValueError(f"unknown LI search model {model}")
    if cache:
        if configure_cache is None:
            raise ValueError("a profile with resultCache needs the provider's configure_cache callback")
        configure_cache(cache)
    return lineb_solve(surface, positions, atom_masses, return_orbit=return_orbit,
                       batch_surface=batch_surface, **options)
