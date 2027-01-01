/* LI-NEB / instanton C ABI contract smoke.
 * Built and run by tests/lineb_abi.rs against the cdylib. */
#include "rginstanton.h"
#include "main_abi_contract.h"
#include <math.h>
#include <stdio.h>
#include <string.h>

#define N_IMAGES 5
#define N_ATOMS 1
#define DOF (3 * N_ATOMS)

static rginstanton_status_t surface(void *user, rginstanton_surface_request_t *req) {

  if (req->version.major != RGINSTANTON_ABI_MAJOR || req->n_atoms != N_ATOMS) {
    return RGINSTANTON_SHAPE;
  }
  const int64_t rows =
      (req->flags & RGINSTANTON_REQ_ONE_IMAGE) ? 1 : req->n_images;
  if (user) *(int64_t *)user += rows;
  for (int64_t r = 0; r < rows; ++r) {
    const double *p = req->positions + r * DOF;
    double *g = req->gradients + r * DOF;
    const double x = p[0], y = p[1], z = p[2];
    const double s = 1.0 / cosh(x);
    req->energies[r] = s * s + y * y + z * z;
    g[0] = -2.0 * s * s * tanh(x);
    g[1] = 2.0 * y;
    g[2] = 2.0 * z;
  }
  return RGINSTANTON_OK;
}

/* The forces of surface in eV with its energies in hartree. */
static rginstanton_status_t wrong_unit(void *user, rginstanton_surface_request_t *req) {
  const rginstanton_status_t status = surface(user, req);
  const int64_t rows =
      (req->flags & RGINSTANTON_REQ_ONE_IMAGE) ? 1 : req->n_images;
  for (int64_t i = 0; i < rows * DOF; ++i) req->gradients[i] *= 27.2114;
  return status;
}

/* A bond that stretches over a barrier. Its first atom is held at the origin
 * with the force constant in user, which is 1 without one. */
static rginstanton_status_t held_pair(void *user, rginstanton_surface_request_t *req) {
  const double field = user ? *(const double *)user : 1.;
  const int64_t rows =
      (req->flags & RGINSTANTON_REQ_ONE_IMAGE) ? 1 : req->n_images;
  for (int64_t r = 0; r < rows; ++r) {
    const double *p = req->positions + 6 * r;
    double *g = req->gradients + 6 * r;
    double bond = 0., held = 0.;
    for (int k = 0; k < 3; ++k) {
      bond += (p[3 + k] - p[k]) * (p[3 + k] - p[k]);
      held += 0.5 * field * p[k] * p[k];
    }
    bond = sqrt(bond);
    const double s = 1. / cosh(bond - 2.);
    req->energies[r] = s * s + held;
    for (int k = 0; k < 3; ++k) {
      g[3 + k] = -2. * s * s * tanh(bond - 2.) * (p[3 + k] - p[k]) / bond;
      g[k] = field * p[k] - g[3 + k];
    }
  }
  return RGINSTANTON_OK;
}

/* Energies from surface, with an error of at most 1e-7 that changes at each point. */
static rginstanton_status_t noisy(void *user, rginstanton_surface_request_t *req) {
  const rginstanton_status_t status = surface(user, req);
  const int64_t rows =
      (req->flags & RGINSTANTON_REQ_ONE_IMAGE) ? 1 : req->n_images;
  for (int64_t r = 0; r < rows; ++r) {
    double x = req->positions[r * DOF], fraction;
    uint64_t bits;
    memcpy(&bits, &x, sizeof bits);
    bits = (bits ^ (bits >> 30)) * UINT64_C(0xbf58476d1ce4e5b9);
    bits = (bits ^ (bits >> 27)) * UINT64_C(0x94d049bb133111eb);
    fraction = (double)((bits ^ (bits >> 31)) >> 11) / 9007199254740992.;
    req->energies[r] += 1e-7 * (2. * fraction - 1.);
  }
  return status;
}

static int fail(const char *msg, rginstanton_status_t st) {
  fprintf(stderr, "%s (%s)\n", msg, rginstanton_status_name(st));
  return 1;
}

static void seed_path(double *pos) {
  const double turning = acosh(sqrt(1.0 / 0.25));
  const double end = 0.5 * turning;
  memset(pos, 0, sizeof(double) * (size_t)N_IMAGES * DOF);
  for (int i = 0; i < N_IMAGES; ++i) {
    pos[i * DOF] = -end + 2.0 * end * (double)i / (double)(N_IMAGES - 1);
  }
}

int main(void) {
  if ((rginstanton_abi_version() & 0xffff) != (int)RGINSTANTON_ABI_MINOR) {
    return fail("abi minor", RGINSTANTON_ABI_MISMATCH);
  }
  if (rginstanton_lineb_config_default(1e-3, 1e-3, NULL) !=
      RGINSTANTON_INVALID_PARAMETER) {
    return fail("null config default", RGINSTANTON_INVALID_PARAMETER);
  }

  rginstanton_lineb_config_t cfg;
  memset(&cfg, 0, sizeof cfg);
  if (rginstanton_lineb_config_default(1e-3, 1e-3, &cfg) != RGINSTANTON_OK) {
    return fail("config default", RGINSTANTON_SOLVER);
  }
  if (cfg.opt_tol != 1e-3 || cfg.perp_tol != 1e-3 || cfg.spring != 0.1 ||
      cfg.endpoint_scale != 0.2 || cfg.time_step != 0.1 || cfg.max_move != 0.2 ||
      cfg.turning_width != 1e-3 || cfg.hbar != 1.0 || cfg.boltzmann != 1.0 ||
      cfg.quadrature_pairs != 4) {
    fprintf(stderr, "unexpected defaults\n");
    return 1;
  }

  double pos[N_IMAGES * DOF];
  double out_pos[N_IMAGES * DOF];
  double masses[N_ATOMS] = {1.0};
  rginstanton_lineb_result_t result;
  memset(&result, 0, sizeof result);
  seed_path(pos);

  if (rginstanton_lineb_solve(NULL, N_IMAGES, N_ATOMS, pos, masses, 0, 0.25, 1, 0,
                           surface, NULL, out_pos,
                           &result) != RGINSTANTON_INVALID_PARAMETER) {
    return fail("null cfg", RGINSTANTON_INVALID_PARAMETER);
  }
  if (rginstanton_lineb_solve(&cfg, N_IMAGES, N_ATOMS, pos, masses, 0, 0.25, 1, 0,
                           NULL, NULL, out_pos, &result) != RGINSTANTON_NULL_SURFACE) {
    return fail("null surface", RGINSTANTON_NULL_SURFACE);
  }
  if (rginstanton_lineb_solve(&cfg, N_IMAGES, N_ATOMS, pos, masses, 0, 0.25, 1, 0,
                           surface, NULL, out_pos, NULL) != RGINSTANTON_NULL_REPORT) {
    return fail("null result", RGINSTANTON_NULL_REPORT);
  }
  if (rginstanton_lineb_solve(&cfg, 2, N_ATOMS, pos, masses, 0, 0.25, 1, 0, surface,
                           NULL, out_pos, &result) != RGINSTANTON_SHAPE) {
    return fail("too few images", RGINSTANTON_SHAPE);
  }
  if (rginstanton_lineb_solve(&cfg, N_IMAGES, N_ATOMS, pos, masses, 2, 0.25, 1, 0,
                           surface, NULL, out_pos,
                           &result) != RGINSTANTON_INVALID_PARAMETER) {
    return fail("bad molecular", RGINSTANTON_INVALID_PARAMETER);
  }
  if (rginstanton_lineb_solve(&cfg, N_IMAGES, N_ATOMS, pos, masses, 0, 0.25, 1, 1,
                           surface, NULL, out_pos,
                           &result) != RGINSTANTON_INVALID_PARAMETER) {
    return fail("beads=1", RGINSTANTON_INVALID_PARAMETER);
  }

  /* One step cannot meet the defaults; the ABI returns STALLED. */
  const rginstanton_status_t stalled =
      rginstanton_lineb_solve(&cfg, N_IMAGES, N_ATOMS, pos, masses, 0, 0.25, 1, 0,
                           surface, NULL, out_pos, &result);
  if (stalled != RGINSTANTON_STALLED) {
    return fail("unconverged must be STALLED", stalled);
  }
  if (strstr(rginstanton_last_error(), "nudged force") == NULL ||
      strstr(rginstanton_last_error(), "perpendicular force") == NULL) {
    fprintf(stderr, "missing convergence detail: %s\n", rginstanton_last_error());
    return 1;
  }
  if (result.iterations < 1 || !isnan(result.log_rate_over_reactant)) {
    fprintf(stderr, "stalled result iterations=%lld log_rate=%g\n",
            (long long)result.iterations, result.log_rate_over_reactant);
    return 1;
  }
  /* The hint of a stalled search evaluates the surface, and those rows count too. */
  int64_t stalled_rows = 0;
  seed_path(pos);
  const rginstanton_status_t blamed =
      rginstanton_lineb_solve(&cfg, N_IMAGES, N_ATOMS, pos, masses, 0, 0.25, 1, 0,
                           wrong_unit, &stalled_rows, out_pos, &result);
  if (blamed != RGINSTANTON_STALLED ||
      strstr(rginstanton_last_error(), "do not match the energies") == NULL ||
      result.optimizer_calls != stalled_rows) {
    fprintf(stderr, "stalled on wrong forces: %s, optimizer_calls=%lld, rows=%lld: %s\n",
            rginstanton_status_name(blamed), (long long)result.optimizer_calls,
            (long long)stalled_rows, rginstanton_last_error());
    return 1;
  }

  /* Loose tolerances, path only: beads 0 leaves log_rate NaN. */
  if (rginstanton_lineb_config_default(0.5, 0.5, &cfg) != RGINSTANTON_OK) {
    return fail("loose config", RGINSTANTON_SOLVER);
  }
  seed_path(pos);
  const rginstanton_status_t ok =
      rginstanton_lineb_solve(&cfg, N_IMAGES, N_ATOMS, pos, masses, 0, 0.25, 200, 0,
                           surface, NULL, out_pos, &result);
  if (ok != RGINSTANTON_OK) {
    return fail("path-only solve", ok);
  }
  if (rginstanton_last_error()[0] != '\0') {
    fprintf(stderr, "successful solve retained an error: %s\n", rginstanton_last_error());
    return 1;
  }
  if (!isfinite(result.action) || !isfinite(result.half_period) ||
      !isfinite(result.half_period_dynamics) || !isfinite(result.temperature) ||
      !isfinite(result.temperature_dynamics) ||
      !isnan(result.log_rate_over_reactant) || result.rate_calls != 0 ||
      result.iterations < 1) {
    fprintf(stderr,
            "path result action=%g half=%g half_dyn=%g T=%g Td=%g log=%g "
            "rate_calls=%lld iter=%lld\n",
            result.action, result.half_period, result.half_period_dynamics,
            result.temperature, result.temperature_dynamics,
            result.log_rate_over_reactant, (long long)result.rate_calls,
            (long long)result.iterations);
    return 1;
  }

  if (!isnan(rginstanton_lineb_energy_noise())) {
    fprintf(stderr, "noise in smooth energies: %g\n", rginstanton_lineb_energy_noise());
    return 1;
  }

  rginstanton_lineb_config_t tight;
  if (rginstanton_lineb_config_default(1e-5, 1e-5, &tight) != RGINSTANTON_OK) {
    return fail("tight config", RGINSTANTON_SOLVER);
  }
  const rginstanton_status_t rough =
      rginstanton_lineb_solve(&tight, N_IMAGES, N_ATOMS, pos, masses, 0, 0.25, 2000, 0,
                           noisy, NULL, out_pos, &result);
  const double noise = rginstanton_lineb_energy_noise();
  if (rough != RGINSTANTON_OK || !(noise > 1e-9 && noise < 1e-6)) {
    fprintf(stderr, "noisy energies: %s, noise %g: %s\n", rginstanton_status_name(rough),
            noise, rginstanton_last_error());
    return 1;
  }

  double kappa = 0.2;
  const rginstanton_status_t fixed =
      rginstanton_lineb_solve_with_kappa(&cfg, N_IMAGES, N_ATOMS, pos, masses, 0, 0.25,
                                      200, 0, surface, NULL, out_pos, &result, &kappa);
  if (fixed != RGINSTANTON_OK || !isfinite(result.temperature)) {
    return fail("fixed endpoint coefficient", fixed);
  }
  const double action = result.action;
  const long long iterations = (long long)result.iterations;
  seed_path(pos);
  for (int i = 0; i < N_IMAGES; ++i) pos[i * DOF] *= 4.0;
  const double turning = acosh(2.0);
  const uint32_t integrators[] = {0, RGINSTANTON_LINEB_PROJECTED_VERLET};
  for (size_t i = 0; i < sizeof integrators / sizeof integrators[0]; ++i) {
    const uint32_t options = RGINSTANTON_LINEB_LINEAR_SEED |
                             RGINSTANTON_LINEB_ENDPOINT_CONVERGENCE | integrators[i];
    int64_t callback_rows = 0;
    rginstanton_lineb_counts_t counts = {0};
    const rginstanton_status_t rc = rginstanton_lineb_solve_counted(
        &cfg, N_IMAGES, N_ATOMS, pos, masses, 0, 0.25, 200, 0,
        surface, &callback_rows, out_pos, &result, &kappa, options, &counts);
    if (rc != RGINSTANTON_OK) return fail("linear seed between turning points", rc);
    if (counts.seed <= 0 || counts.seed + counts.optimizer != result.optimizer_calls ||
        counts.preparation + counts.quadrature != result.measure_calls ||
        counts.dynamics != result.dynamics_calls || counts.rate != 0 ||
        counts.seed + counts.optimizer + counts.preparation + counts.quadrature +
            counts.dynamics + counts.rate != callback_rows) {
      fprintf(stderr, "phase counts disagree with observed surface evaluations\n");
      return 1;
    }
    if (fabs(out_pos[0] + turning) > 1e-9 ||
        fabs(out_pos[(N_IMAGES - 1) * DOF] - turning) > 1e-9) {
      fprintf(stderr, "Eckart endpoints differ from analytic turning points\n");
      return 1;
    }
  }
  int64_t negative_modes = 5, modes = 10;
  const rginstanton_status_t diagnostics = rginstanton_lineb_solve_counted_diagnostics(
      &cfg, N_IMAGES, N_ATOMS, pos, masses, 0, 0.25, 200, 0,
      surface, NULL, out_pos, &result, &kappa, RGINSTANTON_LINEB_LINEAR_SEED, NULL,
      &negative_modes, &modes);
  if (diagnostics != RGINSTANTON_OK || negative_modes != -1 || modes != -1) {
    return fail("path-only solve has no measured fluctuation spectrum", diagnostics);
  }
  double orbit_positions[3] = {1.0, 2.0, 3.0};
  rginstanton_lineb_orbit_t orbit = {.capacity = 3, .positions = orbit_positions};
  int64_t checked_rows = 0;
  const rginstanton_status_t short_buffer = rginstanton_lineb_solve_counted_orbit(
      &cfg, N_IMAGES, N_ATOMS, pos, masses, 0, 0.25, 200, 8,
      surface, &checked_rows, out_pos, &result, &kappa, 0, NULL, NULL, NULL, &orbit);
  if (short_buffer != RGINSTANTON_SHAPE || checked_rows != 0 || orbit_positions[0] != 1.0) {
    return fail("orbit buffer capacity validated before surface evaluation", short_buffer);
  }
  const rginstanton_status_t path_without_orbit = rginstanton_lineb_solve_counted_orbit(
      &cfg, N_IMAGES, N_ATOMS, pos, masses, 0, 0.25, 200, 0,
      surface, NULL, out_pos, &result, &kappa, RGINSTANTON_LINEB_LINEAR_SEED,
      NULL, NULL, NULL, &orbit);
  if (path_without_orbit != RGINSTANTON_OK || !isnan(orbit.max_abs_residual) ||
      !isnan(orbit.rms_residual) || orbit.max_bead != -1 || orbit.max_coordinate != -1 ||
      result.rate_calls != 0 || orbit_positions[0] != 1.0) {
    return fail("path-only solve preserves caller's orbit buffers", path_without_orbit);
  }
  enum { beads = 8 };
  double positions[beads * DOF], gradients[beads * DOF];
  int64_t plain_rows = 0, orbit_rows = 0;
  rginstanton_lineb_counts_t plain_counts = {0}, orbit_counts = {0};
  rginstanton_lineb_result_t plain_result = {0};
  const rginstanton_status_t plain = rginstanton_lineb_solve_counted_diagnostics(
      &cfg, N_IMAGES, N_ATOMS, pos, masses, 0, 0.25, 200, beads,
      surface, &plain_rows, out_pos, &plain_result, &kappa, RGINSTANTON_LINEB_LINEAR_SEED,
      &plain_counts, NULL, NULL);
  if (plain != RGINSTANTON_OK) return fail("reference counted rate", plain);
  orbit = (rginstanton_lineb_orbit_t){
      .capacity = beads * DOF, .positions = positions, .gradients = gradients};
  const rginstanton_status_t measured = rginstanton_lineb_solve_counted_orbit(
      &cfg, N_IMAGES, N_ATOMS, pos, masses, 0, 0.25, 200, beads,
      surface, &orbit_rows, out_pos, &result, &kappa, RGINSTANTON_LINEB_LINEAR_SEED,
      &orbit_counts, &negative_modes, &modes, &orbit);
  if (measured != RGINSTANTON_OK) return fail("measured orbit", measured);
  if (orbit_counts.rate <= 0 || plain_rows != orbit_rows ||
      orbit_rows != orbit_counts.seed + orbit_counts.optimizer + orbit_counts.preparation +
                    orbit_counts.quadrature + orbit_counts.dynamics + orbit_counts.rate ||
      plain_counts.rate != orbit_counts.rate ||
      plain_result.log_rate_over_reactant != result.log_rate_over_reactant ||
      negative_modes < 0 || modes <= 0) {
    return fail("orbit diagnostics changed rate or evaluation counts", RGINSTANTON_SOLVER);
  }
  double max_residual = 0., sum_squares = 0.;
  const double omega = beads / (2. * result.half_period);
  for (int b = 0; b < beads; ++b) {
    const double x = positions[b * DOF], s = 1. / cosh(x);
    for (int d = 0; d < DOF; ++d) {
      const int i = b * DOF + d;
      const double gradient = d == 0 ? -2. * s * s * tanh(x) : 2. * positions[i];
      if (!isfinite(gradients[i]) || fabs(gradient - gradients[i]) > 1e-12)
        return fail("measured force at returned orbit coordinate", RGINSTANTON_SOLVER);
      const double residual = gradients[i] + masses[0] * omega * omega *
          (2. * positions[i] - positions[((b + beads - 1) % beads) * DOF + d]
                             - positions[((b + 1) % beads) * DOF + d]);
      max_residual = fmax(max_residual, fabs(residual));
      sum_squares += residual * residual;
    }
  }
  if (!(fabs(orbit.max_abs_residual - max_residual) < 1e-11) ||
      !(fabs(orbit.rms_residual - sqrt(sum_squares / (beads * DOF))) < 1e-11))
    return fail("measured discrete orbit residual", RGINSTANTON_SOLVER);
  printf("orbit beads=%d rows=%lld rate_rows=%lld max_residual=%.8g\n",
         beads, (long long)orbit_rows, (long long)orbit_counts.rate, max_residual);
  rginstanton_lineb_turning_t turning_check = {0};
  orbit_rows = 0;
  const rginstanton_status_t clock_status = rginstanton_lineb_solve_counted_turning(
      &cfg, N_IMAGES, N_ATOMS, pos, masses, 0, 0.25, 200, beads,
      surface, &orbit_rows, out_pos, &result, &kappa,
      RGINSTANTON_LINEB_LINEAR_SEED | RGINSTANTON_LINEB_INTERPOLATED_FORCE_CLOCK,
      &orbit_counts, NULL, NULL, &orbit, &turning_check);
  if (clock_status != RGINSTANTON_OK) return fail("interpolated image force", clock_status);
  const int from_left = turning_check.launch_image == 0;
  const double return_x = positions[(from_left ? beads/2 : 0) * DOF];
  const double other_x = out_pos[(from_left ? N_IMAGES-1 : 0) * DOF];
  const double return_s = 1. / cosh(return_x);
  if ((!from_left && turning_check.launch_image != N_IMAGES-1) ||
      !(fabs(turning_check.energy_residual - (return_s*return_s-0.25)) < 1e-12) ||
      !(fabs(turning_check.max_cartesian_displacement - fabs(return_x-other_x)) < 1e-12) ||
      !(result.half_period == result.half_period_dynamics) ||
      orbit_counts.dynamics != N_IMAGES + 1 ||
      orbit_rows != orbit_counts.seed + orbit_counts.optimizer + orbit_counts.preparation +
                    orbit_counts.quadrature + orbit_counts.dynamics + orbit_counts.rate)
    return fail("turning energy, geometry and measured calls", RGINSTANTON_SOLVER);
  const double image_step = 0.005;
  rginstanton_lineb_rate_diagnostics_t details = {0};
  for (int observed = 0; observed < 2; ++observed) {
    int64_t total_rows = 0;
    const rginstanton_status_t image_rate = rginstanton_lineb_solve_counted_rate(
        &cfg, N_IMAGES, N_ATOMS, pos, masses, 0, 0.25, 200, beads,
        surface, &total_rows, out_pos, &result, &kappa,
        RGINSTANTON_LINEB_LINEAR_SEED | RGINSTANTON_LINEB_INTERPOLATED_HESSIAN,
        &orbit_counts, &negative_modes, &modes, observed ? &orbit : NULL, NULL,
        &image_step, &details);
    if (image_rate != RGINSTANTON_OK) return fail("interpolated image Hessians", image_rate);
    if (details.curvature_evaluations != 2 * N_IMAGES * DOF ||
        details.bead_evaluations != beads || details.image_hessian_step != image_step ||
        result.rate_calls !=
            details.curvature_evaluations + details.bead_evaluations + 2 * DOF ||
        total_rows != orbit_counts.seed + orbit_counts.optimizer + orbit_counts.preparation +
                      orbit_counts.quadrature + orbit_counts.dynamics + orbit_counts.rate)
      return fail("per-phase interpolated Hessian accounting", RGINSTANTON_SOLVER);
    const double from_hessians = rginstanton_lineb_log_rate_hessian_error();
    if (!(from_hessians > 0.) || !(from_hessians < 1e-2) ||
        !(rginstanton_lineb_log_rate_path_error() >= from_hessians))
      return fail("error of a long Hessian step", RGINSTANTON_SOLVER);
    const double from_beads = rginstanton_lineb_log_rate_replica_error();
    if (!(from_beads > 0.) || !(rginstanton_lineb_log_rate_path_error() >= from_beads))
      return fail("error of the number of beads", RGINSTANTON_SOLVER);
    if (rginstanton_lineb_log_rate_noise_shift() != 0.)
      return fail("shift of a rate without noise", RGINSTANTON_SOLVER);
    if (!observed) plain_result = result;
    else if (result.log_rate_over_reactant != plain_result.log_rate_over_reactant)
      return fail("observed interpolated rate differs", RGINSTANTON_SOLVER);
  }
  for (int images = 0; images < 2; ++images) {
    double log_rates[2];
    for (int given = 0; given < 2; ++given) {
      int64_t total_rows = 0;
      const rginstanton_status_t status = rginstanton_lineb_solve_counted_rate(
          &cfg, N_IMAGES, N_ATOMS, pos, masses, 0, 0.25, 200, beads,
          surface, &total_rows, out_pos, &result, &kappa,
          RGINSTANTON_LINEB_LINEAR_SEED |
              (images ? RGINSTANTON_LINEB_INTERPOLATED_HESSIAN : 0),
          &orbit_counts, &negative_modes, &modes, NULL, NULL,
          given ? &image_step : NULL, &details);
      if (status != RGINSTANTON_OK) return fail("step of the Hessians", status);
      const int hessians = (images ? N_IMAGES : beads / 2 + 1) + !given;
      if (details.curvature_evaluations != 2 * DOF * hessians)
        return fail("Hessians of the default and of a given step", RGINSTANTON_SOLVER);
      log_rates[given] = result.log_rate_over_reactant;
    }
    if (log_rates[0] == log_rates[1] || !(fabs(log_rates[0] - log_rates[1]) < 1e-2))
      return fail("rates of the default and of a given step", RGINSTANTON_SOLVER);
  }
  const double lost_step = 1e-16;
  int64_t lost_rows = 0;
  const rginstanton_status_t lost = rginstanton_lineb_solve_counted_rate(
      &cfg, N_IMAGES, N_ATOMS, pos, masses, 0, 0.25, 200, beads,
      surface, &lost_rows, out_pos, &result, &kappa,
      RGINSTANTON_LINEB_LINEAR_SEED | RGINSTANTON_LINEB_INTERPOLATED_HESSIAN,
      &orbit_counts, &negative_modes, &modes, NULL, NULL, &lost_step, &details);
  if (lost != RGINSTANTON_INVALID_PARAMETER || !strstr(rginstanton_last_error(), "1e-16") ||
      isfinite(result.log_rate_over_reactant))
    return fail("Hessian step lost in rounding", lost);
  kappa = NAN;
  if (rginstanton_lineb_solve_with_kappa(&cfg, N_IMAGES, N_ATOMS, pos, masses, 0, 0.25,
                                      200, 0, surface, NULL, out_pos, &result, &kappa)
      != RGINSTANTON_INVALID_PARAMETER) {
    return fail("non-finite endpoint coefficient", RGINSTANTON_INVALID_PARAMETER);
  }

  rginstanton_lineb_optimizer_t opt;
  if (rginstanton_lineb_optimizer_default(&opt) != RGINSTANTON_OK) {
    return fail("optimizer_default", RGINSTANTON_INVALID_PARAMETER);
  }
  const int32_t methods[] = {
      RGINSTANTON_LINEB_METHOD_FIRE2,
      RGINSTANTON_LINEB_METHOD_FIRE,
      RGINSTANTON_LINEB_METHOD_LBFGS,
      RGINSTANTON_LINEB_METHOD_BB,
      RGINSTANTON_LINEB_METHOD_QUICKMIN,
      RGINSTANTON_LINEB_METHOD_ODE12R,
      RGINSTANTON_LINEB_METHOD_PROJECTED_VERLET,
  };
  for (size_t i = 0; i < sizeof(methods) / sizeof(methods[0]); ++i) {
    rginstanton_lineb_optimizer_default(&opt);
    opt.method = methods[i];
    if (methods[i] == RGINSTANTON_LINEB_METHOD_LBFGS) {
      opt.lbfgs_memory = 8;
      opt.lbfgs_h0 = 0.2;
    }
    if (methods[i] == RGINSTANTON_LINEB_METHOD_QUICKMIN) {
      opt.quickmin_adapt = 0;
    }
    rginstanton_lineb_result_t mres;
    const rginstanton_status_t ms = rginstanton_lineb_solve_optimizer(
        &cfg, N_IMAGES, N_ATOMS, pos, masses, 0, 0.25, 600, 0,
        surface, NULL, out_pos, &mres, NULL, RGINSTANTON_LINEB_LINEAR_SEED,
        NULL, NULL, NULL, NULL, NULL, NULL, NULL, &opt);
    if (ms != RGINSTANTON_OK || !(fabs(mres.action - action) < 1e-3)) {
      return fail("solve_optimizer method", ms);
    }
  }
  rginstanton_lineb_optimizer_default(&opt);
  opt.method = RGINSTANTON_LINEB_METHOD_LBFGS;
  if (rginstanton_lineb_solve_optimizer(
          &cfg, N_IMAGES, N_ATOMS, pos, masses, 0, 0.25, 200, 0,
          surface, NULL, out_pos, &result, NULL,
          RGINSTANTON_LINEB_LINEAR_SEED | RGINSTANTON_LINEB_PROJECTED_VERLET,
          NULL, NULL, NULL, NULL, NULL, NULL, NULL, &opt) != RGINSTANTON_INVALID_PARAMETER) {
    return fail("conflicting projected_verlet and lbfgs", RGINSTANTON_INVALID_PARAMETER);
  }

  double pair[N_IMAGES * 6] = {0}, pair_out[N_IMAGES * 6];
  const double pair_masses[2] = {4., 1.};
  for (int i = 0; i < N_IMAGES; ++i)
    pair[6 * i + 3] = 2. + 0.9 * acosh(2.) * (2. * i / (N_IMAGES - 1) - 1.);
  for (int32_t molecular = 1; molecular <= 2; ++molecular) {
    const rginstanton_status_t aligned = rginstanton_lineb_solve(
        &cfg, N_IMAGES, 2, pair, pair_masses, molecular, 0.25, 200, 0,
        held_pair, NULL, pair_out, &result);
    if (aligned != RGINSTANTON_INVALID_PARAMETER || isfinite(result.action) ||
        !strstr(rginstanton_last_error(), "molecular 0 in C"))
      return fail("aligned molecule on a fixed surface", aligned);
  }

  double field = 0.;
  const int32_t alignments[] = {RGINSTANTON_LINEB_MASSES_COORDINATES,
                                RGINSTANTON_LINEB_MASSES_COORDINATES,
                                RGINSTANTON_LINEB_MASSES_MOLECULE_ADJACENT};
  /* The pair still turns freely about its held atom. */
  const int32_t motions[] = {5, 2, 0};
  const char *const names[] = {
      "moves along any axis and turns about (0.00, 1.00, 0.00) and (0.00, 0.00, 1.00)",
      "turns about (0.00, 1.00, 0.00) and (0.00, 0.00, 1.00)", ""};
  for (int i = 0; i < 3; ++i) {
    field = i == 1 ? 0.1 : 0.;
    const rginstanton_status_t rated = rginstanton_lineb_solve(
        &cfg, N_IMAGES, 2, pair, pair_masses, alignments[i], 0.25, 2000, 8,
        held_pair, &field, pair_out, &result);
    const int stopped = rated == RGINSTANTON_INVALID_PARAMETER && motions[i] > 0 &&
                        strstr(rginstanton_last_error(), i == 0 ? "molecular 2 in C" : names[i]) != NULL;
    const int named = rated == RGINSTANTON_OK && rginstanton_lineb_free_molecule() == (i == 0) &&
                      rginstanton_lineb_free_motions() == motions[i] &&
                      strcmp(rginstanton_lineb_free_motion_names(), names[i]) == 0;
    if (!stopped && !named) {
      fprintf(stderr, "alignment %d in a field of %g: %s, free %d, %d motions, %s, %s\n",
              alignments[i], field, rginstanton_status_name(rated),
              rginstanton_lineb_free_molecule(), rginstanton_lineb_free_motions(),
              rginstanton_lineb_free_motion_names(), rginstanton_last_error());
      return 1;
    }
  }

  double path_error = 0.;
  for (int32_t relaxed = 0; relaxed < 2; ++relaxed) {
    const rginstanton_status_t path = rginstanton_lineb_solve(
        &cfg, N_IMAGES, N_ATOMS, pos, masses, 0, 0.25, 2000, relaxed ? 64 : 0,
        surface, NULL, out_pos, &result);
    const double error = rginstanton_lineb_log_rate_path_error();
    if (path != RGINSTANTON_OK || (relaxed ? !(error < 0.1) : !isnan(error)) ||
        rginstanton_lineb_path_error_is_lower_limit()) {
      fprintf(stderr, "path error %g with a rate %d\n", error, relaxed);
      return 1;
    }
    path_error = error;
  }
  double wide[N_IMAGES * DOF], curvature[N_IMAGES * DOF * DOF] = {0};
  int64_t every[N_IMAGES];
  for (int i = 0; i < N_IMAGES; ++i) {
    every[i] = i;
    for (int k = 0; k < DOF; ++k) {
      const double off = k == 1 ? 0.3 - 0.3 * pow(2. * i / (N_IMAGES - 1) - 1., 2) : 0.;
      wide[i * DOF + k] = out_pos[i * DOF + k] + off;
      curvature[i * DOF * DOF + k * (DOF + 1)] = 1.;
    }
    const double s = 1. / cosh(out_pos[i * DOF]);
    curvature[i * DOF * DOF] = 4. * s * s - 6. * s * s * s * s;
  }
  const rginstanton_status_t bowed = rginstanton_lineb_rate_from_hessians(
      &cfg, N_IMAGES, N_ATOMS, wide, masses, 0, 0.25, 64, N_IMAGES, every, curvature,
      surface, NULL, 0, &result, NULL, NULL);
  if (bowed != RGINSTANTON_OK || !(rginstanton_lineb_log_rate_path_error() > 10. * path_error)) {
    fprintf(stderr, "bowed band: %s, path error %g after %g, %s\n", rginstanton_status_name(bowed),
            rginstanton_lineb_log_rate_path_error(), path_error, rginstanton_last_error());
    return 1;
  }
  const double bowed_rate = result.log_rate_over_reactant;
  const int64_t bowed_calls = result.rate_calls;
  if (rginstanton_lineb_ring_relaxed() != 0 || *rginstanton_lineb_ring_kept_reason())
    return fail("ring relaxed without the option", bowed);
  const rginstanton_status_t eased = rginstanton_lineb_rate_from_hessians(
      &cfg, N_IMAGES, N_ATOMS, wide, masses, 0, 0.25, 64, N_IMAGES, every, curvature,
      surface, NULL, RGINSTANTON_LINEB_RELAX_RING, &result, NULL, NULL);
  if (eased != RGINSTANTON_OK || rginstanton_lineb_ring_relaxed() != 1 ||
      *rginstanton_lineb_ring_kept_reason() ||
      !(rginstanton_lineb_log_rate_path_error() < 0.1) ||
      result.log_rate_over_reactant == bowed_rate || result.rate_calls <= bowed_calls) {
    fprintf(stderr, "relaxed ring: %s, %d, path error %g, %s, %s\n",
            rginstanton_status_name(eased), rginstanton_lineb_ring_relaxed(),
            rginstanton_lineb_log_rate_path_error(), rginstanton_lineb_ring_kept_reason(),
            rginstanton_last_error());
    return 1;
  }

  const int64_t large[] = {RGINSTANTON_LINEB_MAX_BEADS + 1, (int64_t)1 << 40, INT64_MAX};
  const int64_t ends[2] = {0, N_IMAGES - 1};
  double blocks[2 * DOF * DOF] = {0};
  for (int i = 0; i < 3; ++i) {
    rginstanton_status_t s = rginstanton_lineb_solve(
        &cfg, N_IMAGES, N_ATOMS, pos, masses, 0, 0.25, 200, large[i], surface, NULL, out_pos, &result);
    if (s != RGINSTANTON_INVALID_PARAMETER || !strstr(rginstanton_last_error(), "65536 beads"))
      return fail("too many beads", s);
    s = rginstanton_lineb_rate_from_hessians(&cfg, N_IMAGES, N_ATOMS, pos, masses, 0, 0.25, large[i], 2,
                                             ends, blocks, surface, NULL, 0, &result, NULL, NULL);
    if (s != RGINSTANTON_INVALID_PARAMETER || !strstr(rginstanton_last_error(), "65536 beads"))
      return fail("too many beads for Hessians", s);
    s = rginstanton_lineb_rate_from_hessians(&cfg, N_IMAGES, N_ATOMS, pos, masses, 0, 0.25, 8, large[i],
                                             ends, blocks, surface, NULL, 0, &result, NULL, NULL);
    if (s != RGINSTANTON_INVALID_PARAMETER) return fail("too many support indices", s);
    rginstanton_lineb_config_t fine = cfg;
    fine.quadrature_pairs = large[i];
    s = rginstanton_lineb_solve(
        &fine, N_IMAGES, N_ATOMS, pos, masses, 0, 0.25, 200, 0, surface, NULL, out_pos, &result);
    if (s != RGINSTANTON_INVALID_PARAMETER || !strstr(rginstanton_last_error(), "4096 Simpson pairs"))
      return fail("too many quadrature pairs", s);
  }

  printf("RGINSTANTON_LINEB_ABI_OK action=%.6g iter=%lld\n", action, iterations);
  return 0;
}
