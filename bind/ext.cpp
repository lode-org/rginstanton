// SPDX-License-Identifier: MIT
#include <rginstanton.h>
#include <rgbind/rgbind.hpp>
#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>
#include <tuple>
#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <initializer_list>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace nb = nanobind;
namespace {
using Matrix = nb::ndarray<const double, nb::ndim<2>, nb::c_contig, nb::device::cpu>;
using Vector = nb::ndarray<const double, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
template <typename Array>
Array callback_array(nb::handle value, const char *name, std::initializer_list<std::size_t> shape) {
  Array array;
  if (!nb::try_cast(value, array, false)) {
    nb::ndarray<nb::ro, nb::device::cpu> source;
    const std::string label = std::string("surface callback ") + name;
    if (!nb::try_cast(value, source, false))
      throw std::invalid_argument(label + " must be a CPU array");
    using Code = nb::dlpack::dtype_code;
    const auto dtype = source.dtype();
    const auto code = static_cast<Code>(dtype.code);
    if (dtype.lanes != 1 || (code != Code::Int && code != Code::UInt && code != Code::Float &&
                             code != Code::Bfloat))
      throw std::invalid_argument(label + " must have a real numeric dtype");
    if (source.ndim() != shape.size())
      throw std::invalid_argument(label + " needs " + std::to_string(shape.size()) +
                                  " dimensions, received " + std::to_string(source.ndim()));
    if (!nb::try_cast(value, array))
      throw std::invalid_argument(label + " cannot be converted to contiguous CPU float64");
  }
  std::size_t axis = 0;
  for (const auto extent : shape) {
    if (array.shape(axis) != extent)
      throw std::invalid_argument(std::string("surface callback ") + name + " axis " +
                                  std::to_string(axis) + " needs length " + std::to_string(extent) +
                                  ", received " + std::to_string(array.shape(axis)));
    ++axis;
  }
  return array;
}

void copy_callback_result(nb::object result, std::size_t rows, std::size_t dof, double *e, double *g) {
  if (!nb::isinstance<nb::tuple>(result)) {
    throw std::invalid_argument("surface callback must return (energy, gradient)");
  }
  nb::tuple pair = nb::cast<nb::tuple>(result);
  if (pair.size() != 2) {
    throw std::invalid_argument("surface callback must return (energy, gradient)");
  }
  const auto energy = callback_array<Vector>(pair[0], "energy", {rows});
  const auto gradient = callback_array<Matrix>(pair[1], "gradient", {rows, dof});
  std::memcpy(e, energy.data(), rows * sizeof(double));
  std::memcpy(g, gradient.data(), rows * dof * sizeof(double));
}

void call_python_surface(const nb::callable &fn, std::size_t rows, std::size_t dof, const double *x,
                         double *e, double *g) {
  const std::size_t n = rows * dof == 0 ? 1 : rows * dof;
  auto *raw = new double[n];
  if (rows * dof != 0) {
    std::memcpy(raw, x, rows * dof * sizeof(double));
  }
  nb::capsule owner(raw, [](void *ptr) noexcept { delete[] static_cast<double *>(ptr); });
  const std::size_t shape[2] = {rows, dof};
  nb::ndarray<nb::numpy, double> arr(raw, 2, shape, owner);
  nb::object result = fn(arr);
  copy_callback_result(result, rows, dof, e, g);
}
struct SurfaceCallback {
  nb::callable *fn;
  rgbind::CallContext *ctx;
  std::string error;
};

extern "C" rginstanton_status_t python_surface(void *user, rginstanton_surface_request_t *req) {
  auto *state = static_cast<SurfaceCallback *>(user);
  if (state == nullptr || req == nullptr || req->positions == nullptr || req->energies == nullptr ||
      req->gradients == nullptr || req->n_images <= 0 || req->n_atoms <= 0) {
    return RGINSTANTON_INVALID_PARAMETER;
  }
  const std::size_t rows = static_cast<std::size_t>(req->n_images);
  const std::size_t dof = static_cast<std::size_t>(req->n_atoms) * 3;
  try {
    nb::gil_scoped_acquire gil;
    if (!gil.is_valid()) {
      return RGINSTANTON_SURFACE_FAILED;
    }
    call_python_surface(*state->fn, rows, dof, req->positions, req->energies, req->gradients);
    if (PyErr_CheckSignals() < 0) {
      nb::python_error err;
      state->ctx->capture(err);
      return RGINSTANTON_SURFACE_FAILED;
    }
    return RGINSTANTON_OK;
  } catch (nb::python_error &err) {
    state->ctx->capture(err);
    return RGINSTANTON_SURFACE_FAILED;
  } catch (const std::exception &err) {
    state->error = err.what();
    return RGINSTANTON_SURFACE_FAILED;
  }
}
nb::ndarray<nb::numpy, double> copy_matrix(const std::vector<double> &values, std::size_t rows,
                                           std::size_t cols) {
  const std::size_t n = rows * cols == 0 ? 1 : rows * cols;
  auto *raw = new double[n];
  if (!values.empty() && rows * cols != 0) {
    std::memcpy(raw, values.data(), rows * cols * sizeof(double));
  }
  nb::capsule owner(raw, [](void *ptr) noexcept { delete[] static_cast<double *>(ptr); });
  const std::size_t shape[2] = {rows, cols};
  return nb::ndarray<nb::numpy, double>(raw, 2, shape, owner);
}
struct LinebOrbitPy {
  std::size_t beads = 0;
  std::size_t dof = 0;
  std::vector<double> positions;
  std::vector<double> gradients;
  double max_abs_residual = 0.;
  double rms_residual = 0.;
  std::int64_t max_bead = -1;
  std::int64_t max_coordinate = -1;
};

struct LinebResultPy {
  std::optional<LinebOrbitPy> orbit;
  rginstanton_lineb_turning_t turning{};
  rginstanton_lineb_search_diagnostics_t search{};
  rginstanton_lineb_rate_diagnostics_t rate_diagnostics{};
  std::vector<double> positions;
  std::int64_t n_images = 0;
  std::int64_t n_atoms = 0;
  double action = 0.0;
  double half_period = 0.0;
  double half_period_dynamics = 0.0;
  double temperature = 0.0;
  double temperature_dynamics = 0.0;
  double log_rate_over_reactant = 0.0;
  std::int64_t iterations = 0;
  std::int64_t optimizer_calls = 0;
  std::int64_t measure_calls = 0;
  std::int64_t dynamics_calls = 0;
  std::int64_t rate_calls = 0;
  std::optional<std::int64_t> negative_modes;
  std::optional<std::int64_t> modes;
  std::optional<double> energy_noise;
  std::optional<double> log_rate_path_error;
  std::optional<double> log_rate_hessian_error;
  std::optional<double> log_rate_noise_shift;
  bool path_error_is_lower_limit = false;
  std::optional<bool> ring_relaxed;
  std::string ring_kept_reason;
  rginstanton_lineb_counts_t counts{};
};

std::string canonical_token(const std::string &raw) {
  std::string out;
  out.reserve(raw.size());
  for (unsigned char ch : raw) {
    if (ch == '-' || ch == ' ') {
      out.push_back('_');
    } else {
      out.push_back(static_cast<char>(std::tolower(ch)));
    }
  }
  return out;
}

int32_t parse_method_token(const std::string &raw) {
  const std::string tok = canonical_token(raw);
  if (tok == "fire2") return RGINSTANTON_LINEB_METHOD_FIRE2;
  if (tok == "fire") return RGINSTANTON_LINEB_METHOD_FIRE;
  if (tok == "lbfgs" || tok == "l_bfgs") return RGINSTANTON_LINEB_METHOD_LBFGS;
  if (tok == "bb" || tok == "barzilai_borwein") return RGINSTANTON_LINEB_METHOD_BB;
  if (tok == "quickmin" || tok == "quick_min") return RGINSTANTON_LINEB_METHOD_QUICKMIN;
  if (tok == "ode12r") return RGINSTANTON_LINEB_METHOD_ODE12R;
  if (tok == "projected_verlet") return RGINSTANTON_LINEB_METHOD_PROJECTED_VERLET;
  throw nb::value_error(("unknown LI-NEB method: " + raw +
                         " (expected fire2, fire, lbfgs, bb, quickmin, ode12r, or projected_verlet)")
                            .c_str());
}

int32_t parse_fire_variant_token(const std::string &raw) {
  const std::string tok = canonical_token(raw);
  if (tok == "rgmin" || tok == "default") return RGINSTANTON_LINEB_FIRE_VARIANT_RGMIN;
  if (tok == "guenole2020" || tok == "guenole_2020") return RGINSTANTON_LINEB_FIRE_VARIANT_GUENOLE2020;
  throw nb::value_error(
      ("unknown FIRE variant: " + raw + " (expected rgmin or guenole2020)").c_str());
}

void refuse_large_ring(std::int64_t beads) {
  if (beads > RGINSTANTON_LINEB_MAX_BEADS)
    throw nb::value_error(("beads must be at most " + std::to_string(RGINSTANTON_LINEB_MAX_BEADS) +
                           ", received " + std::to_string(beads)).c_str());
}

std::string free_motion_warning() {
  const int32_t count = rginstanton_lineb_free_motions();
  if (count == 0) return {};
  const std::string wrong = ", so with molecular=False the rate counts these motions as vibrations and is wrong";
  if (rginstanton_lineb_free_molecule() != 0)
    return "the energy doesn't change when the molecule moves or turns" + wrong + ": set molecular=True";
  const std::string names = rginstanton_lineb_free_motion_names();
  const std::string motions = names.empty()
      ? "along at least " + std::to_string(count) + " of the 6 motions of the whole molecule"
      : "when the molecule " + names;
  return "the energy doesn't change " + motions + wrong +
         ". The surface holds other motions, so molecular=True is no way out";
}

/** Where the Hessians of a rate come from. */
enum class HessianSource { measured, given, relaxed };

/** What the last call did with its ring: nothing, relaxed it, or kept that of
 * the band for a reason. */
void read_rate_details(LinebResultPy &out) {
  const double shift = rginstanton_lineb_log_rate_noise_shift();
  if (!std::isnan(shift)) out.log_rate_noise_shift = shift;
  const int32_t relaxed = rginstanton_lineb_ring_relaxed();
  if (relaxed != 0) out.ring_relaxed = relaxed > 0;
  out.ring_kept_reason = rginstanton_lineb_ring_kept_reason();
}

/** What the caller can do when the Hessians have most of the error. */
std::string hessian_remedy(HessianSource source) {
  switch (source) {
    case HessianSource::given:
      return "the Hessians have noise: take them from forces with less noise or over another step";
    case HessianSource::relaxed:
      return "noise in the forces puts the Hessians at the relaxed ring off: use forces with less noise";
    default:
      return "noise in the forces or the step puts the Hessians off: set a longer image_hessian_step against noise, "
             "a shorter one if it is above a few thousandths of the path, or use forces with less noise";
  }
}

std::string path_warning(const LinebResultPy &out, double error, HessianSource source) {
  const bool kept = out.ring_relaxed && !*out.ring_relaxed;
  const std::string reason = "the ring did not relax, because " + out.ring_kept_reason;
  if (!(error > 0.5)) return kept ? reason + ": log_rate_over_reactant is that of the band" : std::string();
  if (std::isinf(error))
    return "the band is too far from the ring that is at rest at its temperature to tell how far "
           "log_rate_over_reactant is off: " +
           (kept ? "relax the band further on the surface that gives the rate. " + reason
                 : std::string("set relax_ring=True, or relax the band further on the surface that gives the rate"));
  char size[32];
  std::snprintf(size, sizeof size, "%.2g", error);
  const std::string off = std::string("log_rate_over_reactant is off by about ") + size +
                          (out.path_error_is_lower_limit ? " or more" : "");
  if (out.log_rate_hessian_error.value_or(0.0) > 0.5 * error)
    return off + " because " + hessian_remedy(source) + (kept ? ". " + reason : std::string());
  if (out.ring_relaxed && *out.ring_relaxed)
    return off + " although the ring is relaxed: use more beads or forces with less noise";
  return "the band is no converged instanton of this surface, and " + off +
         " for this reason: relax the band further on the surface that gives the rate" +
         (kept ? ", or use more beads if it has converged there. " + reason
               : ", set relax_ring=True, or use more beads if it has converged there");
}

void warn(const std::string &text) {
  if (!text.empty() && PyErr_WarnEx(PyExc_RuntimeWarning, text.c_str(), 1) < 0) throw nb::python_error();
}

/** The surface failed, but not for this status: it did so beside the path or at
 * a moved copy of the molecule, which a rate does without. Only an interrupt
 * still counts then. */
void rethrow_if_it_counts(rgbind::CallContext &ctx, rginstanton_status_t status) {
  try {
    ctx.rethrow_if_set();
  } catch (nb::python_error &error) {
    const bool stopped = status != RGINSTANTON_OK && status != RGINSTANTON_INVALID_PARAMETER;
    if (stopped || !error.matches(PyExc_Exception)) throw;
  }
}

LinebResultPy lineb_solve_python(nb::callable fn, Matrix positions, Vector atom_masses, double energy,
                                 double opt_tol, double perp_tol, bool molecular, std::int64_t max_steps,
                                 std::int64_t beads, double spring, double endpoint_scale, double time_step,
                                 double max_move, double turning_width, double hbar, double boltzmann,
                                 std::int64_t quadrature_pairs, std::optional<double> endpoint_kappa, bool linear_seed, bool endpoint_convergence, bool projected_verlet, bool return_orbit, bool interpolated_force_clock, bool interpolated_hessian, std::optional<double> image_hessian_step, bool batch_surface, std::optional<bool> adjacent_alignment,
                                 std::optional<std::string> resolved_fields_json, const std::vector<int32_t> &atomic_numbers,
                                 const std::vector<int32_t> &frozen_atomic_numbers, const std::vector<double> &frozen_positions,
                                 std::optional<std::string> method, std::int64_t lbfgs_memory,
                                 std::optional<double> lbfgs_h0, std::string fire_variant,
                                 std::optional<bool> quickmin_adapt, bool relax_ring) {
  const std::int64_t n_images = static_cast<std::int64_t>(positions.shape(0));
  const std::int64_t n_atoms = static_cast<std::int64_t>(atom_masses.shape(0));
  if (n_images < 3 || n_atoms <= 0) {
    throw nb::value_error("lineb_solve needs at least three images and one atom");
  }
  if (resolved_fields_json) {
#ifndef RGINSTANTON_WITH_GPRIDGE
    throw nb::value_error("GPRidge search requires a build with RGINSTANTON_GPRIDGE enabled");
#endif
    if (atomic_numbers.size() != static_cast<std::size_t>(n_atoms) || frozen_positions.size() != 3*frozen_atomic_numbers.size())
      throw nb::value_error("GPRidge needs one species per mobile atom and three coordinates per fixed atom");
  }
  if (adjacent_alignment.value_or(false) && !molecular) {
    throw nb::value_error("adjacent_alignment requires molecular=True");
  }
  if (molecular && n_atoms < 2) {
    throw nb::value_error("molecular lineb_solve needs at least two atoms");
  }
  if (positions.shape(1) != static_cast<std::size_t>(3 * n_atoms)) {
    throw nb::value_error("positions must be shaped (n_images, 3 * n_atoms)");
  }
  if (max_steps < 1) {
    throw nb::value_error("max_steps must be positive");
  }
  if (beads < 0 || beads == 1) {
    throw nb::value_error("beads must be zero or at least two");
  }
  refuse_large_ring(beads);

  rginstanton_lineb_optimizer_t optimizer{};
  const rginstanton_status_t opt_defaults = rginstanton_lineb_optimizer_default(&optimizer);
  if (opt_defaults != RGINSTANTON_OK) {
    throw nb::value_error(rginstanton_status_name(opt_defaults));
  }
  if (method) {
    optimizer.method = parse_method_token(*method);
  }
  optimizer.fire_variant = parse_fire_variant_token(fire_variant);
  optimizer.lbfgs_memory = lbfgs_memory;
  if (lbfgs_h0) {
    optimizer.lbfgs_h0 = *lbfgs_h0;
  }
  if (quickmin_adapt) {
    optimizer.quickmin_adapt = *quickmin_adapt ? 1 : 0;
  }

  rginstanton_lineb_config_t cfg{};
  const rginstanton_status_t defaults = rginstanton_lineb_config_default(opt_tol, perp_tol, &cfg);
  if (defaults != RGINSTANTON_OK) {
    throw nb::value_error(rginstanton_status_name(defaults));
  }
  cfg.spring = spring;
  cfg.endpoint_scale = endpoint_scale;
  cfg.time_step = time_step;
  cfg.max_move = max_move;
  cfg.turning_width = turning_width;
  cfg.hbar = hbar;
  cfg.boltzmann = boltzmann;
  cfg.quadrature_pairs = quadrature_pairs;

  const std::size_t count =
      static_cast<std::size_t>(n_images) * static_cast<std::size_t>(n_atoms) * 3u;
  LinebResultPy out;
  rginstanton_lineb_orbit_t descriptor{};
  if (return_orbit && beads > 0) {
    auto &orbit = out.orbit.emplace();
    orbit.beads = static_cast<std::size_t>(beads);
    orbit.dof = positions.shape(1);
    if (orbit.beads > orbit.positions.max_size() / orbit.dof) {
      throw nb::value_error("LI orbit is too large");
    }
    descriptor.capacity = orbit.beads * orbit.dof;
    orbit.positions.resize(descriptor.capacity);
    orbit.gradients.resize(descriptor.capacity);
    descriptor.positions = orbit.positions.data();
    descriptor.gradients = orbit.gradients.data();
  }
  const std::vector<double> seed(positions.data(), positions.data() + count);
  const std::vector<double> masses(atom_masses.data(), atom_masses.data() + n_atoms);
  std::vector<double> optimized(count, 0.0);
  rginstanton_lineb_result_t result{};
  std::int64_t negative_modes = -1, modes = -1;
  rginstanton_lineb_counts_t counts{};
  rgbind::CallContext ctx;
  SurfaceCallback state{&fn, &ctx};
  rginstanton_status_t status = RGINSTANTON_OK;
  {
    nb::gil_scoped_release release;
    const uint32_t options = (linear_seed ? RGINSTANTON_LINEB_LINEAR_SEED : 0u) |
                             (endpoint_convergence ? RGINSTANTON_LINEB_ENDPOINT_CONVERGENCE : 0u) |
                             (projected_verlet ? RGINSTANTON_LINEB_PROJECTED_VERLET : 0u) |
                             (interpolated_force_clock ? RGINSTANTON_LINEB_INTERPOLATED_FORCE_CLOCK : 0u) |
                             (interpolated_hessian ? RGINSTANTON_LINEB_INTERPOLATED_HESSIAN : 0u) |
                             (batch_surface ? RGINSTANTON_LINEB_BATCH_SURFACE : 0u) |
                             (relax_ring ? RGINSTANTON_LINEB_RELAX_RING : 0u);
    auto arguments = std::make_tuple(&cfg, n_images, n_atoms, seed.data(), masses.data(),
                                  molecular ? (adjacent_alignment.value_or(true) ? RGINSTANTON_LINEB_MASSES_MOLECULE_ADJACENT : RGINSTANTON_LINEB_MASSES_MOLECULE) : RGINSTANTON_LINEB_MASSES_COORDINATES, energy, max_steps, beads, python_surface,
                                  &state, optimized.data(), &result, endpoint_kappa ? &*endpoint_kappa : nullptr, options, &counts, &negative_modes, &modes, out.orbit ? &descriptor : nullptr, &out.turning, image_hessian_step ? &*image_hessian_step : nullptr, &out.rate_diagnostics, &optimizer);
#ifdef RGINSTANTON_WITH_GPRIDGE
    if (resolved_fields_json) {
      auto environment=std::make_tuple(resolved_fields_json->c_str(), atomic_numbers.data(),
          static_cast<int64_t>(frozen_atomic_numbers.size()), frozen_atomic_numbers.data(), frozen_positions.data(), &out.search);
      status=std::apply(rginstanton_lineb_solve_configured_optimizer,std::tuple_cat(arguments,environment));
    } else
#endif
    {status=std::apply(rginstanton_lineb_solve_optimizer,arguments);}
  }
  const double energy_noise = rginstanton_lineb_energy_noise();
  const std::string free_motions = free_motion_warning();
  const double path_error = rginstanton_lineb_log_rate_path_error();
  const double hessian_error = rginstanton_lineb_log_rate_hessian_error();
  const bool lower_limit = rginstanton_lineb_path_error_is_lower_limit() != 0;
  if (ctx.has_error()) {
    try {
      rethrow_if_it_counts(ctx, status);
    } catch (nb::python_error &error) {
      if (resolved_fields_json && counts.optimizer > 0) {
        nb::dict observations;
        observations["seed_requests"] = counts.seed;
        observations["optimization_requests"] = counts.optimizer;
        observations["training_evaluations"] = out.search.training_evaluations;
        observations["audit_evaluations"] = out.search.audit_evaluations;
        error.value().attr("lineb_counts") = observations;
      }
      throw;
    }
  }
  if (status != RGINSTANTON_OK) {
    if (!state.error.empty()) throw std::invalid_argument(state.error);
    throw std::runtime_error(std::string(rginstanton_status_name(status)) + ": " + rginstanton_last_error());
  }

  if (out.orbit) {
    out.orbit->max_abs_residual = descriptor.max_abs_residual;
    out.orbit->rms_residual = descriptor.rms_residual;
    out.orbit->max_bead = descriptor.max_bead;
    out.orbit->max_coordinate = descriptor.max_coordinate;
  }
  out.positions = std::move(optimized);
  out.n_images = n_images;
  out.n_atoms = n_atoms;
  out.action = result.action;
  out.half_period = result.half_period;
  out.half_period_dynamics = result.half_period_dynamics;
  out.temperature = result.temperature;
  out.temperature_dynamics = result.temperature_dynamics;
  out.log_rate_over_reactant = result.log_rate_over_reactant;
  out.iterations = result.iterations;
  out.optimizer_calls = result.optimizer_calls;
  out.measure_calls = result.measure_calls;
  out.dynamics_calls = result.dynamics_calls;
  out.rate_calls = result.rate_calls;
  out.counts = counts;
  if (negative_modes >= 0) out.negative_modes = negative_modes;
  if (modes >= 0) out.modes = modes;
  if (!std::isnan(energy_noise)) out.energy_noise = energy_noise;
  if (!std::isnan(path_error)) out.log_rate_path_error = path_error;
  if (!std::isnan(hessian_error)) out.log_rate_hessian_error = hessian_error;
  out.path_error_is_lower_limit = lower_limit;
  read_rate_details(out);
  warn(free_motions);
  warn(path_warning(out, path_error, HessianSource::measured));
  return out;
}

using Tensor3 = nb::ndarray<const double, nb::ndim<3>, nb::c_contig, nb::device::cpu>;

LinebResultPy lineb_rate_from_hessians_python(
    nb::callable fn, Matrix positions, Vector atom_masses, double energy, std::int64_t beads,
    Tensor3 hessians, std::optional<std::vector<std::int64_t>> support_indices,
    bool molecular, double hbar, double boltzmann, std::int64_t quadrature_pairs,
    bool interpolated_force_clock, bool batch_surface, std::optional<bool> adjacent_alignment, bool relax_ring) {
  const std::int64_t n_images = static_cast<std::int64_t>(positions.shape(0));
  const std::int64_t n_atoms = static_cast<std::int64_t>(atom_masses.shape(0));
  const std::size_t dof = static_cast<std::size_t>(3 * n_atoms);
  if (n_images < 3 || n_atoms <= 0 || beads < 2) {
    throw nb::value_error("lineb_rate_from_hessians needs >= 3 images, >= 1 atom, and >= 2 beads");
  }
  refuse_large_ring(beads);
  if (positions.shape(1) != dof) {
    throw nb::value_error("positions must be shaped (n_images, 3 * n_atoms)");
  }
  if (adjacent_alignment.value_or(false) && !molecular) {
    throw nb::value_error("adjacent_alignment requires molecular=True");
  }
  const std::int64_t n_supports = static_cast<std::int64_t>(hessians.shape(0));
  if (n_supports < 2 || hessians.shape(1) != dof || hessians.shape(2) != dof) {
    throw nb::value_error("hessians must be shaped (n_supports, 3 * n_atoms, 3 * n_atoms)");
  }
  std::vector<std::int64_t> supports;
  if (support_indices) {
    supports = *support_indices;
  } else {
    if (n_supports != n_images) {
      throw nb::value_error("support_indices is required when len(hessians) != n_images");
    }
    supports.resize(static_cast<std::size_t>(n_images));
    for (std::int64_t i = 0; i < n_images; ++i) supports[static_cast<std::size_t>(i)] = i;
  }
  if (static_cast<std::int64_t>(supports.size()) != n_supports) {
    throw nb::value_error("support_indices length must match hessians.shape[0]");
  }
  rginstanton_lineb_config_t cfg{};
  const rginstanton_status_t defaults = rginstanton_lineb_config_default(1e-3, 1e-3, &cfg);
  if (defaults != RGINSTANTON_OK) {
    throw nb::value_error(rginstanton_status_name(defaults));
  }
  cfg.hbar = hbar;
  cfg.boltzmann = boltzmann;
  cfg.quadrature_pairs = quadrature_pairs;

  const std::size_t count = static_cast<std::size_t>(n_images) * dof;
  const std::vector<double> pos(positions.data(), positions.data() + count);
  const std::vector<double> masses(atom_masses.data(), atom_masses.data() + n_atoms);
  const std::vector<double> h_buf(hessians.data(),
                                  hessians.data() + static_cast<std::size_t>(n_supports) * dof * dof);
  rginstanton_lineb_result_t result{};
  std::int64_t negative_modes = -1, modes = -1;
  rgbind::CallContext ctx;
  SurfaceCallback state{&fn, &ctx};
  rginstanton_status_t status = RGINSTANTON_OK;
  {
    nb::gil_scoped_release release;
    const uint32_t options =
        (interpolated_force_clock ? RGINSTANTON_LINEB_INTERPOLATED_FORCE_CLOCK : 0u) |
        (batch_surface ? RGINSTANTON_LINEB_BATCH_SURFACE : 0u) |
        (relax_ring ? RGINSTANTON_LINEB_RELAX_RING : 0u);
    const int32_t mass_mode =
        molecular ? (adjacent_alignment.value_or(true) ? RGINSTANTON_LINEB_MASSES_MOLECULE_ADJACENT
                                        : RGINSTANTON_LINEB_MASSES_MOLECULE)
                  : RGINSTANTON_LINEB_MASSES_COORDINATES;
    status = rginstanton_lineb_rate_from_hessians(
        &cfg, n_images, n_atoms, pos.data(), masses.data(), mass_mode, energy, beads, n_supports,
        supports.data(), h_buf.data(), python_surface, &state, options, &result, &negative_modes,
        &modes);
  }
  const double energy_noise = rginstanton_lineb_energy_noise();
  const std::string free_motions = free_motion_warning();
  const double path_error = rginstanton_lineb_log_rate_path_error();
  const double hessian_error = rginstanton_lineb_log_rate_hessian_error();
  const bool lower_limit = rginstanton_lineb_path_error_is_lower_limit() != 0;
  rethrow_if_it_counts(ctx, status);
  if (status != RGINSTANTON_OK) {
    if (!state.error.empty()) throw std::invalid_argument(state.error);
    throw std::runtime_error(std::string(rginstanton_status_name(status)) + ": " +
                             rginstanton_last_error());
  }
  LinebResultPy out;
  out.positions = pos;
  out.n_images = n_images;
  out.n_atoms = n_atoms;
  out.action = result.action;
  out.half_period = result.half_period;
  out.half_period_dynamics = result.half_period_dynamics;
  out.temperature = result.temperature;
  out.temperature_dynamics = result.temperature_dynamics;
  out.log_rate_over_reactant = result.log_rate_over_reactant;
  out.measure_calls = result.measure_calls;
  out.dynamics_calls = result.dynamics_calls;
  out.rate_calls = result.rate_calls;
  if (negative_modes >= 0) out.negative_modes = negative_modes;
  if (modes >= 0) out.modes = modes;
  if (!std::isnan(energy_noise)) out.energy_noise = energy_noise;
  if (!std::isnan(path_error)) out.log_rate_path_error = path_error;
  if (!std::isnan(hessian_error)) out.log_rate_hessian_error = hessian_error;
  out.path_error_is_lower_limit = lower_limit;
  read_rate_details(out);
  warn(free_motions);
  // A relaxed ring has Hessians of its own in place of those given.
  const bool relaxed = out.ring_relaxed.value_or(false);
  warn(path_warning(out, path_error, relaxed ? HessianSource::relaxed : HessianSource::given));
  return out;
}

} // namespace

NB_MODULE(_core, m) {
  nb::class_<LinebOrbitPy>(m, "LinebOrbit")
      .def_prop_ro("positions", [](const LinebOrbitPy &o) { return copy_matrix(o.positions, o.beads, o.dof); },
                   nb::rv_policy::move, "Measured Cartesian positions over one imaginary-time period.")
      .def_prop_ro("gradients", [](const LinebOrbitPy &o) { return copy_matrix(o.gradients, o.beads, o.dof); },
                   nb::rv_policy::move, "Cartesian energy gradients paired with the measured positions.")
      .def_ro("max_abs_residual", &LinebOrbitPy::max_abs_residual)
      .def_ro("rms_residual", &LinebOrbitPy::rms_residual)
      .def_ro("max_bead", &LinebOrbitPy::max_bead)
      .def_ro("max_coordinate", &LinebOrbitPy::max_coordinate);

  nb::class_<LinebResultPy>(m, "LinebResult")
      .def_ro("orbit", &LinebResultPy::orbit, "Bead observations when requested for a rate.")
      .def_prop_ro(
          "positions",
          [](const LinebResultPy &report) {
            return copy_matrix(report.positions, static_cast<std::size_t>(report.n_images),
                               static_cast<std::size_t>(3 * report.n_atoms));
          },
          nb::rv_policy::move, "Optimized images shaped (n_images, 3 * n_atoms).")
      .def_prop_ro("action", [](const LinebResultPy &report) { return report.action; },
                   "Spline abbreviated action W.")
      .def_prop_ro("half_period", [](const LinebResultPy &report) { return report.half_period; },
                   "Half period from the action energy derivative.")
      .def_prop_ro("half_period_dynamics",
                   [](const LinebResultPy &report) { return report.half_period_dynamics; },
                   "Half period from constrained dynamics along the path.")
      .def_prop_ro("temperature", [](const LinebResultPy &report) { return report.temperature; },
                   "Instanton temperature from half_period.")
      .def_prop_ro("temperature_dynamics",
                   [](const LinebResultPy &report) { return report.temperature_dynamics; },
                   "Instanton temperature from half_period_dynamics.")
      .def_prop_ro("log_rate_over_reactant",
                   [](const LinebResultPy &report) { return report.log_rate_over_reactant; },
                   "Projected log flux, or NaN when beads is 0. With molecular=True the translations and rotations of the whole molecule are projected out, and an absolute rate needs their factors.")
      .def_prop_ro("search_counts", [](const LinebResultPy &r) {
          nb::dict d;
          d["training_evaluations"] = r.search.training_evaluations;
          d["training_rows"] = r.search.training_rows;
          d["audit_evaluations"] = r.search.audit_evaluations;
          d["model_fits"] = r.search.model_fits;
          d["model_predictions"] = r.search.model_predictions;
          d["proposal_iterations"] = r.search.proposal_iterations;
          d["accepted_proposals"] = r.search.accepted_proposals;
          return d;
      })
      .def_prop_ro("curvature_evaluations", [](const LinebResultPy &r) { return r.rate_diagnostics.curvature_evaluations; })
      .def_prop_ro("bead_evaluations", [](const LinebResultPy &r) { return r.rate_diagnostics.bead_evaluations; })
      .def_prop_ro("image_hessian_step", [](const LinebResultPy &r) -> std::optional<double> {
          const auto h = r.rate_diagnostics.image_hessian_step;
          return std::isfinite(h) ? std::optional<double>(h) : std::nullopt;
      })
      .def_prop_ro("turning", [](const LinebResultPy &report) -> nb::object {
          const auto &t = report.turning;
          if (t.launch_image < 0) return nb::none();
          nb::dict values;
          values["launch_image"] = t.launch_image;
          values["path_arc_length"] = t.path_arc_length;
          values["return_arc"] = t.return_arc;
          values["max_cartesian_displacement"] = t.max_cartesian_displacement;
          values["energy_residual"] = t.energy_residual;
          values["endpoint_energy_difference"] = t.endpoint_energy_difference;
          return values;
      }, "Measured return-turn agreement in the surface's units, or None.")
      .def_ro("negative_modes", &LinebResultPy::negative_modes,
              "Number of negative retained fluctuation eigenvalues, or None without a rate. It is one, because a rate with another number is an error.")
      .def_ro("energy_noise", &LinebResultPy::energy_noise,
              "Standard deviation of the noise in the energies where it decided how finely half_period was measured, or None.")
      .def_ro("log_rate_path_error", &LinebResultPy::log_rate_path_error,
              "Estimate of how far log_rate_over_reactant is off because the band is not the orbit of its temperature or its Hessians have an error. Above 0.5 it gives a RuntimeWarning. It holds the change of the action and of the prefactor when the ring takes two steps to the orbit, the error of the number of beads, and log_rate_hessian_error. It is infinite where the band is too far from the orbit to tell. A small value and no warning do not prove the rate right, because two steps may not reach the orbit. None without a rate or where it can't be told.")
      .def_ro("path_error_is_lower_limit", &LinebResultPy::path_error_is_lower_limit,
              "Whether log_rate_path_error leaves something out, because the change of the prefactor, the error of an odd number of beads or that of the image_hessian_step could not be told, as where the surface fails beside the path, or because noise in the Hessians hides how stiff a direction of the ring is.")
      .def_ro("log_rate_hessian_error", &LinebResultPy::log_rate_hessian_error,
              "The part of log_rate_path_error that comes from the Hessians, by noise in the forces and by the image_hessian_step. For the default step it holds the size of what was taken out. More steps of the band don't help against it. Where noise could turn a direction of the ring down, this direction counts 1.3 or more. Of Hessians that the caller gives, only the noise can be told, and from symmetric ones only for a molecule that moves and turns freely. None where it can't be told.")
      .def_ro("log_rate_noise_shift", &LinebResultPy::log_rate_noise_shift,
              "What log_rate_over_reactant lost because noise in the Hessians raises it on average. A soft vibration that the noise makes softer raises ln k by more than one that it makes stiffer lowers it. Its size also counts in log_rate_hessian_error. 0 below 1e-4, and where the noise is too large to tell it, so that only the error holds it. None without a rate.")
      .def_ro("ring_relaxed", &LinebResultPy::ring_relaxed,
              "Whether the rate is that of the relaxed ring (True) or that of the band because the ring did not relax (False). None without relax_ring=True or without a rate.")
      .def_ro("ring_kept_reason", &LinebResultPy::ring_kept_reason,
              "Why the ring did not relax, or an empty text.")
      .def_ro("modes", &LinebResultPy::modes,
              "Fluctuation eigenvalues retained after gauge projection, or None without a rate.")
      .def_prop_ro("iterations", [](const LinebResultPy &report) { return report.iterations; },
                   "Optimizer steps taken.")
      .def_prop_ro("surface_calls", [](const LinebResultPy &report) {
        const auto &c = report.counts;
        nb::dict calls;
        calls["seed"] = c.seed;
        calls["optimization"] = c.optimizer;
        calls["path_preparation"] = c.preparation;
        calls["quadrature"] = c.quadrature;
        calls["dynamics"] = c.dynamics;
        calls["rate"] = c.rate;
        calls["total"] = c.seed + c.optimizer + c.preparation + c.quadrature + c.dynamics + c.rate;
        return calls;
      }, nb::sig("def surface_calls(self) -> dict[str, int]"),
         "Energy and gradient evaluations of individual configurations, by phase.")
      .def_prop_ro("optimizer_calls",
                   [](const LinebResultPy &report) { return report.optimizer_calls; },
                   "Surface evaluations for seed preparation and optimizer steps.")
      .def_prop_ro("measure_calls", [](const LinebResultPy &report) { return report.measure_calls; },
                   "Surface evaluations for path preparation and quadrature.")
      .def_prop_ro("dynamics_calls",
                   [](const LinebResultPy &report) { return report.dynamics_calls; },
                   "Surface evaluations of the constrained dynamics.")
      .def_prop_ro("rate_calls", [](const LinebResultPy &report) { return report.rate_calls; },
                   "Surface evaluations of the harmonic rate, or 0 when beads is 0.");

  m.def(
      "lineb_solve", &lineb_solve_python, nb::arg("surface"), nb::arg("positions").noconvert(),
      nb::arg("atom_masses").noconvert(), nb::arg("energy"), nb::arg("opt_tol"), nb::arg("perp_tol"),
      nb::arg("molecular") = false, nb::arg("max_steps") = static_cast<std::int64_t>(1000),
      nb::arg("beads") = static_cast<std::int64_t>(0), nb::arg("spring") = 0.1,
      nb::arg("endpoint_scale") = 0.2, nb::arg("time_step") = 0.1, nb::arg("max_move") = 0.2,
      nb::arg("turning_width") = 1e-3, nb::arg("hbar") = 1.0, nb::arg("boltzmann") = 1.0,
      nb::arg("quadrature_pairs") = static_cast<std::int64_t>(4), nb::arg("endpoint_kappa") = nb::none(),
      nb::arg("linear_seed") = false, nb::arg("endpoint_convergence") = false,
      nb::arg("projected_verlet") = false, nb::arg("return_orbit") = false, nb::arg("interpolated_force_clock") = false,
      nb::arg("interpolated_hessian") = false, nb::arg("image_hessian_step") = nb::none(),
      nb::arg("batch_surface") = false, nb::arg("adjacent_alignment") = nb::none(),
      nb::arg("resolved_fields_json") = nb::none(), nb::arg("atomic_numbers") = std::vector<int32_t>{},
      nb::arg("frozen_atomic_numbers") = std::vector<int32_t>{}, nb::arg("frozen_positions") = std::vector<double>{},
      nb::arg("method") = nb::none(), nb::arg("lbfgs_memory") = static_cast<std::int64_t>(10),
      nb::arg("lbfgs_h0") = nb::none(), nb::arg("fire_variant") = std::string("rgmin"),
      nb::arg("quickmin_adapt") = nb::none(), nb::arg("relax_ring") = false,
      nb::sig(
          "def lineb_solve(surface: collections.abc.Callable[..., "
          "tuple[numpy.typing.NDArray[numpy.float64], numpy.typing.NDArray[numpy.float64]]], "
          "positions: numpy.typing.NDArray[numpy.float64], atom_masses: numpy.typing.NDArray[numpy.float64], "
          "energy: float, opt_tol: float, perp_tol: float, molecular: bool = False, max_steps: int = 1000, "
          "beads: int = 0, spring: float = 0.1, endpoint_scale: float = 0.2, time_step: float = 0.1, "
          "max_move: float = 0.2, turning_width: float = 0.001, hbar: float = 1.0, boltzmann: float = 1.0, "
          "quadrature_pairs: int = 4, endpoint_kappa: float | None = None, linear_seed: bool = False, endpoint_convergence: bool = False, projected_verlet: bool = False, return_orbit: bool = False, interpolated_force_clock: bool = False, interpolated_hessian: bool = False, image_hessian_step: float | None = None, batch_surface: bool = False, adjacent_alignment: bool | None = None, resolved_fields_json: str | None = None, atomic_numbers: collections.abc.Sequence[int] = (), frozen_atomic_numbers: collections.abc.Sequence[int] = (), frozen_positions: collections.abc.Sequence[float] = (), method: str | None = None, lbfgs_memory: int = 10, lbfgs_h0: float | None = None, fire_variant: str = 'rgmin', quickmin_adapt: bool | None = None, relax_ring: bool = False) -> LinebResult"),
      "Fixed-energy LI-NEB path and optional harmonic rate. positions is (n_images, 3N). "
      "atom_masses is one positive mass per atom; molecular=False expands them to coordinates, "
      "molecular=True aligns each image of the free molecule to the one before it. "
      "A rate of a free molecule with molecular=False is wrong and gives an error or a RuntimeWarning. "
      "adjacent_alignment=False aligns every image to the first one, which makes the action too large when the molecule turns far along the band. The default callback receives one image. "
      "With batch_surface=True, surface(x) receives (rows, 3N) and returns (rows,) energies "
      "and (rows, 3N) gradients in input order. Call counts count geometries. "
      "relax_ring=True takes the rate from the stationary ring next to the band, at the temperature of the band, for two to three times the evaluations of the rate. A band that has converged can leave a soft vibration far from its place, and log_rate_path_error is large then. When the ring does not relax, the rate and its error are those of the band and a RuntimeWarning tells why. "
      "beads=0 skips the rate and leaves log_rate_over_reactant as NaN. "
      "image_hessian_step=None takes 3e-3 of the Cartesian length of the path and takes out the error of this step, "
      "as the Hessian in the middle of the path over twice the step shows it. A given step is used as it is. "
      "log_rate_hessian_error tells what noise in the forces and the step do to the rate. "
      "A step below 1e-11 times the largest Cartesian coordinate raises RuntimeError. A calculator exception "
      "propagates. An unconverged search raises with the C status.");

  m.def(
      "lineb_rate_from_hessians", &lineb_rate_from_hessians_python, nb::arg("surface"),
      nb::arg("positions").noconvert(), nb::arg("atom_masses").noconvert(), nb::arg("energy"),
      nb::arg("beads"), nb::arg("hessians").noconvert(), nb::arg("support_indices") = nb::none(),
      nb::arg("molecular") = false, nb::arg("hbar") = 1.0, nb::arg("boltzmann") = 1.0,
      nb::arg("quadrature_pairs") = static_cast<std::int64_t>(4),
      nb::arg("interpolated_force_clock") = false, nb::arg("batch_surface") = false,
      nb::arg("adjacent_alignment") = nb::none(), nb::arg("relax_ring") = false,
      "Evaluate the harmonic quantum TST rate on a converged path using externally supplied "
      "Cartesian Hessians at support_indices (containing 0 and n_images - 1). Each Hessian has "
      "the axes of its row in positions. A path that has not converged on this surface gives a "
      "RuntimeWarning when log_rate_path_error is above 0.5. No warning is no proof that the rate "
      "is right, because that estimate follows the band for two steps only and can't tell that the "
      "Hessians were taken over a step that is too long. relax_ring=True takes the "
      "rate from the stationary ring next to the band, whose Hessians are differences of the forces "
      "of surface. When the ring does not relax, the rate is that of the band and a RuntimeWarning "
      "tells why.");
}
