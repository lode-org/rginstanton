"""Run a callback-backed instanton calculation with an rgconf profile."""
import json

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
    "adjacentAlignment": "adjacent_alignment",
    "method": "method", "lbfgsMemory": "lbfgs_memory", "lbfgsH0": "lbfgs_h0",
    "fireVariant": "fire_variant", "quickminAdapt": "quickmin_adapt",
}


def _resolved_fields(rgconf, profile, text, path):
    for name in ("resolve_lineb_ini_fields", "resolve_ini_fields"):
        resolver = getattr(rgconf, name, None)
        if resolver is not None:
            return resolver(profile, text, path)

    # rgconf 0.1.0 writes canonical key=value lines with a trailing status.
    fields = {}
    for line in rgconf.resolve_ini(profile, text, path).splitlines():
        if not line.startswith("lineb."):
            continue
        key, _, value_and_status = line.partition("=")
        value, _, _status = value_and_status.rpartition(" ")
        if key in ("lineb.resultCache", "lineb.searchModel"):
            fields[key] = value
        elif key.removeprefix("lineb.") in _OPTIONS:
            fields[key] = None if value == "unset" else json.loads(value)
    return fields


def lineb_solve_from_ini(surface, positions, atom_masses, text, *, profile="eonLegacyIni",
                         path="stdin.ini", return_orbit=False, batch_surface=False,
                         configure_cache=None, atomic_numbers=(), frozen_atomic_numbers=(), frozen_positions=()):
    """Solve with the geometry provided by the caller and settings from rgconf.

    The profile supplies physical hbar and Boltzmann constants. Pass the
    provider's cache configurator when the profile requests a native cache.
    """
    import rgconf

    fields = _resolved_fields(rgconf, profile, text, path)
    options = {option: fields["lineb." + field] for field, option in _OPTIONS.items()
               if "lineb." + field in fields and fields["lineb." + field] is not None}
    for key in ("energy", "opt_tol", "perp_tol", "hbar", "boltzmann"):
        if key not in options:
            raise ValueError(f"resolved LI-NEB profile is missing {key}")
    for key in ("endpoint_kappa", "image_hessian_step"):
        if options.get(key) == 0:
            options[key] = None
    model = fields.get("lineb.searchModel", "direct")
    if model == "gpridge":
        if not hasattr(rgconf, "resolve_lineb_ini_fields"):
            raise ValueError("configured GPRidge searches require rgconf.resolve_lineb_ini_fields")
        options.update(resolved_fields_json=json.dumps(fields, allow_nan=False), atomic_numbers=atomic_numbers,
                       frozen_atomic_numbers=frozen_atomic_numbers, frozen_positions=frozen_positions)
    elif model != "direct":
        raise ValueError(f"unknown LI search model {model}")
    cache = fields.get("lineb.resultCache")
    if cache:
        if configure_cache is None:
            raise ValueError("a profile with resultCache needs the provider's configure_cache callback")
        configure_cache(cache)
    return lineb_solve(surface, positions, atom_masses, return_orbit=return_orbit,
                       batch_surface=batch_surface, **options)
