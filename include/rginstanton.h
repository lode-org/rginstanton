#ifndef RGINSTANTON_H
#define RGINSTANTON_H
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
#define RGINSTANTON_ABI_MAJOR 1
#define RGINSTANTON_ABI_MINOR 0
#define RGINSTANTON_REQ_ONE_IMAGE (1ull << 0)
#define RGINSTANTON_REQ_CLIMBING_IMAGE (1ull << 1)
typedef struct {
  uint32_t major;
  uint32_t minor;
} rginstanton_version_t;

#define RGINSTANTON_VERSION_INIT                                                  \
  { RGINSTANTON_ABI_MAJOR, RGINSTANTON_ABI_MINOR }

typedef enum {
  RGINSTANTON_OK = 0,
  RGINSTANTON_NULL_SESSION = -1,
  RGINSTANTON_NULL_BAND = -2,
  RGINSTANTON_NULL_SURFACE = -3,
  RGINSTANTON_NULL_REPORT = -4,
  RGINSTANTON_SHAPE = -5,
  RGINSTANTON_SURFACE_FAILED = -6,
  RGINSTANTON_NON_FINITE = -7,
  RGINSTANTON_SOLVER = -8,
  RGINSTANTON_ABI_MISMATCH = -9,
  RGINSTANTON_ALLOC = -10,
  RGINSTANTON_INVALID_PARAMETER = -11,
  /** rginstanton_band_evaluation: no evaluation at the current band. */
  RGINSTANTON_NO_EVALUATION = -12,
  /**
   * A band step left the band unchanged while its largest force
   * component is above force_tol; the band is unchanged.
   */
  RGINSTANTON_STALLED = -13,
  /** The constrained-ensemble tail still drifts after equilibration. */
  RGINSTANTON_NOT_EQUILIBRATED = -14,
  /** The constrained-ensemble tail has too few effective samples. */
  RGINSTANTON_INSUFFICIENT_EFFECTIVE_SAMPLES = -15,
  /**
   * A geodesic interpolation used all of its sweeps with an image still
   * moving. The outputs hold the last iterate.
   */
  RGINSTANTON_NOT_CONVERGED = -16,
  /**
   * A solution-landscape search met its node limit or its force-evaluation
   * limit. The report's counts are the nodes already accepted and the
   * evaluations already performed. Node and edge queries have no pathway.
   */
  RGINSTANTON_LANDSCAPE_BOUND = -17
} rginstanton_status_t;
typedef struct {
  rginstanton_version_t version;
  uint64_t flags;
  int64_t n_images;
  int64_t n_atoms;
  const double *positions;
  double *energies;
  double *gradients;
  int64_t image;
} rginstanton_surface_request_t;

typedef rginstanton_status_t (*rginstanton_surface_fn)(void *user,
                                                 rginstanton_surface_request_t *req);

int32_t rginstanton_abi_version(void);
const char *rginstanton_status_name(rginstanton_status_t status);
const char *rginstanton_last_error(void);
#define RGINSTANTON_HAS_LINEB 1

/**
 * Fixed-energy LI-NEB controls for rginstanton_lineb_solve.
 * Initialize with rginstanton_lineb_config_default before changing fields.
 * Units are the caller's. opt_tol and perp_tol are absolute force norms
 * in mass-weighted coordinates.
 */
typedef struct {
  double opt_tol;
  double perp_tol;
  double spring;
  double endpoint_scale;
  double time_step;
  double max_move;
  double turning_width;
  double hbar;
  double boltzmann;
  int64_t quadrature_pairs;
} rginstanton_lineb_config_t;

/**
 * Path, temperature and rate summary from rginstanton_lineb_solve.
 * log_rate_over_reactant is the projected log flux, or NaN with zero beads.
 * Absolute molecular rates require the reactant and rigid-body factors.
 */
typedef struct {
  double action;
  double half_period;
  double half_period_dynamics;
  double temperature;
  double temperature_dynamics;
  double log_rate_over_reactant;
  int64_t iterations;
  int64_t optimizer_calls;
  int64_t measure_calls;
  int64_t dynamics_calls;
  int64_t rate_calls;
} rginstanton_lineb_result_t;

/**
 * Fill out with the solver defaults for the given force tolerances.
 * Returns RGINSTANTON_INVALID_PARAMETER when out is NULL.
 */
rginstanton_status_t rginstanton_lineb_config_default(double opt_tol, double perp_tol,
                                                rginstanton_lineb_config_t *out);

/**
 * Optimize a fixed-energy tunneling path and optionally its harmonic
 * quantum TST rate. Positions are contiguous image, atom,
 * xyz (n_images * n_atoms * 3). atom_masses holds n_atoms positive
 * masses: molecular 0 expands each mass to the three Cartesian
 * coordinates without rigid alignment; molecular 2 aligns each image of
 * the molecule to the one before it by a quaternion fit, the default of
 * the Rust and Python interfaces; molecular 1 aligns every image to the
 * first, which makes the action too large when the molecule turns far
 * along the band. With 1 and 2 a surface whose energy changes when the
 * whole molecule moves or turns is RGINSTANTON_INVALID_PARAMETER; use 0
 * there. A rate of a free molecule with 0 is wrong, and
 * rginstanton_lineb_free_molecule tells so after the call.
 * beads 0 returns the path only and writes NaN into
 * log_rate_over_reactant; beads must be 0 or from 2 to
 * RGINSTANTON_LINEB_MAX_BEADS. An unconverged
 * path returns RGINSTANTON_STALLED after writing the last images into
 * optimized_positions. Reuses the host surface callback through
 * CSurface and LinebConfig validation.
 */
rginstanton_status_t rginstanton_lineb_solve(const rginstanton_lineb_config_t *cfg,
                                       int64_t n_images, int64_t n_atoms,
                                       const double *positions,
                                       const double *atom_masses,
                                       int32_t molecular, double energy,
                                       int64_t max_steps, int64_t beads,
                                       rginstanton_surface_fn surface, void *user,
                                       double *optimized_positions,
                                       rginstanton_lineb_result_t *out);

/** Solve with fixed endpoint coefficient κ. Pass NULL for the normalized
 * restraint. All other arguments follow rginstanton_lineb_solve. */
rginstanton_status_t rginstanton_lineb_solve_with_kappa(const rginstanton_lineb_config_t *cfg,
                                       int64_t n_images, int64_t n_atoms,
                                       const double *positions,
                                       const double *atom_masses,
                                       int32_t molecular, double energy,
                                       int64_t max_steps, int64_t beads,
                                       rginstanton_surface_fn surface, void *user,
                                       double *optimized_positions,
                                       rginstanton_lineb_result_t *out, const double *endpoint_kappa);

/* Largest beads argument, and largest quadrature_pairs of the configuration.
 * A larger value is RGINSTANTON_INVALID_PARAMETER. */
#define RGINSTANTON_LINEB_MAX_BEADS 65536
#define RGINSTANTON_LINEB_MAX_QUADRATURE_PAIRS 4096

#define RGINSTANTON_LINEB_LINEAR_SEED (1u << 0)
#define RGINSTANTON_LINEB_ENDPOINT_CONVERGENCE (1u << 1)
#define RGINSTANTON_LINEB_PROJECTED_VERLET (1u << 2)
/* Values of the molecular argument of the LI-NEB entry points. Take
 * RGINSTANTON_LINEB_MASSES_MOLECULE_ADJACENT for a free molecule. */
#define RGINSTANTON_LINEB_MASSES_COORDINATES 0
#define RGINSTANTON_LINEB_MASSES_MOLECULE 1
#define RGINSTANTON_LINEB_MASSES_MOLECULE_ADJACENT 2
/* Imaginary-time velocity Verlet on the cubic signed image force. */
#define RGINSTANTON_LINEB_INTERPOLATED_FORCE_CLOCK (1u << 3)
/* Interpolate Cartesian image Hessians onto the equal-time replicas. */
#define RGINSTANTON_LINEB_INTERPOLATED_HESSIAN (1u << 4)
/** Accept surface requests with multiple geometry rows in input order.
 * Both singleton and batched requests carry their row count in n_images.
 * LI-NEB call counts always count geometry rows. */
#define RGINSTANTON_LINEB_BATCH_SURFACE (1u << 5)
/** Take the rate from the stationary ring next to the band, at the temperature
 * of the band. The replicas move there from the band, and their Hessians are
 * measured again. A band that has converged can leave a soft vibration, such as
 * the turn of a methyl group, far from its place, and
 * rginstanton_lineb_log_rate_path_error is large then. The rate takes two to
 * three times as many evaluations, which rate_calls counts, and more where the
 * caller gives the Hessians. The orbit is the relaxed ring. When the ring does not relax, all results are those of the band:
 * read rginstanton_lineb_ring_relaxed() after the call. */
#define RGINSTANTON_LINEB_RELAX_RING (1u << 6)

/** Optimize with a choice of initial path, convergence test, and
 * integrator. Combine RGINSTANTON_LINEB_LINEAR_SEED,
 * RGINSTANTON_LINEB_ENDPOINT_CONVERGENCE, and
 * RGINSTANTON_LINEB_PROJECTED_VERLET in options, or pass
 * zero for the default behavior. */
rginstanton_status_t rginstanton_lineb_solve_options(const rginstanton_lineb_config_t *cfg,
                                       int64_t n_images, int64_t n_atoms,
                                       const double *positions,
                                       const double *atom_masses,
                                       int32_t molecular, double energy,
                                       int64_t max_steps, int64_t beads,
                                       rginstanton_surface_fn surface, void *user,
                                       double *optimized_positions,
                                       rginstanton_lineb_result_t *out, const double *endpoint_kappa, uint32_t options);

/** Disjoint configuration evaluations for one successful solve. */
typedef struct {
  int64_t seed, optimizer, preparation, quadrature, dynamics, rate;
} rginstanton_lineb_counts_t;

/** Same inputs as solve_options, with optional detailed counters. */
rginstanton_status_t rginstanton_lineb_solve_counted(const rginstanton_lineb_config_t *cfg,
                                       int64_t n_images, int64_t n_atoms,
                                       const double *positions,
                                       const double *atom_masses,
                                       int32_t molecular, double energy,
                                       int64_t max_steps, int64_t beads,
                                       rginstanton_surface_fn surface, void *user,
                                       double *optimized_positions,
                                       rginstanton_lineb_result_t *out, const double *endpoint_kappa, uint32_t options,
                                       rginstanton_lineb_counts_t *counts);


#define RGINSTANTON_HAS_LINEB_RATE_DIAGNOSTICS 1

/** Counted solve with the number of negative and total retained fluctuation
 * modes. Each optional output points to a distinct int64_t. A path-only
 * solve or error sets the requested mode counts to -1. */
rginstanton_status_t rginstanton_lineb_solve_counted_diagnostics(const rginstanton_lineb_config_t *cfg,
                                       int64_t n_images, int64_t n_atoms,
                                       const double *positions,
                                       const double *atom_masses,
                                       int32_t molecular, double energy,
                                       int64_t max_steps, int64_t beads,
                                       rginstanton_surface_fn surface, void *user,
                                       double *optimized_positions,
                                       rginstanton_lineb_result_t *out, const double *endpoint_kappa, uint32_t options,
                                       rginstanton_lineb_counts_t *counts, int64_t *negative_modes, int64_t *modes);

#define RGINSTANTON_HAS_LINEB_ORBIT 1

/** Opt-in observations from the rate's own surface calls. Each supplied buffer
 * has capacity doubles, at least beads * 3 * n_atoms. Positions are Cartesian
 * lengths and gradients are energy per length. Rows on the return leg repeat
 * the measured outbound coordinates and gradients. The maximum and RMS
 * discrete equation-of-motion residuals are in energy per length. Indices are
 * zero-based. With no rate, summary values are NaN and indices are -1. */
typedef struct {
    size_t capacity;
    double *positions;
    double *gradients;
    double max_abs_residual;
    double rms_residual;
    int64_t max_bead;
    int64_t max_coordinate;
} rginstanton_lineb_orbit_t;

/** Counted solve with optional bead observations. Distinct non-null output
 * buffers are caller-owned. A null orbit uses the ordinary counted solve. */
rginstanton_status_t rginstanton_lineb_solve_counted_orbit(const rginstanton_lineb_config_t *cfg,
                                       int64_t n_images, int64_t n_atoms,
                                       const double *positions,
                                       const double *atom_masses,
                                       int32_t molecular, double energy,
                                       int64_t max_steps, int64_t beads,
                                       rginstanton_surface_fn surface, void *user,
                                       double *optimized_positions,
                                       rginstanton_lineb_result_t *out, const double *endpoint_kappa, uint32_t options,
                                       rginstanton_lineb_counts_t *counts, int64_t *negative_modes, int64_t *modes,
                                       rginstanton_lineb_orbit_t *orbit);

/** Return-turn agreement for the interpolated-force clock, in the caller's units.
 * launch_image = -1 and the floating fields are NaN without a measured turn. */
typedef struct {
    rginstanton_version_t version;
    uint64_t flags;
    int64_t launch_image;
    double path_arc_length;
    double return_arc;
    double max_cartesian_displacement;
    double energy_residual;
    double endpoint_energy_difference;
} rginstanton_lineb_turning_t;

/** Counted orbit solve with optional return-turn geometry and energy checks. */
rginstanton_status_t rginstanton_lineb_solve_counted_turning(const rginstanton_lineb_config_t *cfg,
                                       int64_t n_images, int64_t n_atoms,
                                       const double *positions,
                                       const double *atom_masses,
                                       int32_t molecular, double energy,
                                       int64_t max_steps, int64_t beads,
                                       rginstanton_surface_fn surface, void *user,
                                       double *optimized_positions,
                                       rginstanton_lineb_result_t *out, const double *endpoint_kappa, uint32_t options,
                                       rginstanton_lineb_counts_t *counts, int64_t *negative_modes, int64_t *modes,
                                       rginstanton_lineb_orbit_t *orbit, rginstanton_lineb_turning_t *turning);

/** Geometry counts within the rate, and the Cartesian finite-difference
 * displacement used at the path images (NaN for direct or path-only solves).
 * curvature_evaluations has those of the Hessian that corrects the default
 * displacement. */
typedef struct {
    rginstanton_version_t version;
    uint64_t flags;
    int64_t curvature_evaluations;
    int64_t bead_evaluations;
    double image_hessian_step;
} rginstanton_lineb_rate_diagnostics_t;

#define RGINSTANTON_HAS_LINEB_REPLICA_HESSIAN_STEP 1
/** Counted solve with selectable image-Hessian interpolation. A null step
 * uses 3e-3 of the Cartesian length of the path and takes the error of this step
 * out, as the Hessian in the middle of the path over twice the step shows it.
 * That takes two gradients for each coordinate. A given step is used as it is,
 * for the Hessians of the images and for those of the replicas. The latter need
 * RGINSTANTON_HAS_LINEB_REPLICA_HESSIAN_STEP. A step below 1e-11 times the largest Cartesian coordinate of an image
 * returns RGINSTANTON_INVALID_PARAMETER. Optional diagnostic and orbit output
 * buffers add no energy or gradient requests. */
rginstanton_status_t rginstanton_lineb_solve_counted_rate(const rginstanton_lineb_config_t *cfg,
                                       int64_t n_images, int64_t n_atoms,
                                       const double *positions,
                                       const double *atom_masses,
                                       int32_t molecular, double energy,
                                       int64_t max_steps, int64_t beads,
                                       rginstanton_surface_fn surface, void *user,
                                       double *optimized_positions,
                                       rginstanton_lineb_result_t *out, const double *endpoint_kappa, uint32_t options,
                                       rginstanton_lineb_counts_t *counts, int64_t *negative_modes, int64_t *modes,
                                       rginstanton_lineb_orbit_t *orbit, rginstanton_lineb_turning_t *turning,
                                       const double *image_hessian_step, rginstanton_lineb_rate_diagnostics_t *rate_diagnostics);

/** Counts from the model-assisted band proposal. True training and audit rows
 * also appear in the optimizer phase count. Predictions never enter that count.
 * Training and audit evaluations count successful physical responses. On
 * acquisition failure, counts.seed and counts.optimizer contain attempted
 * callback rows, including the failed request. Each accepted proposal is one band. */
typedef struct {
    int64_t training_evaluations, training_rows, audit_evaluations;
    int64_t model_fits, model_predictions, proposal_iterations, accepted_proposals;
} rginstanton_lineb_search_diagnostics_t;

/** Available when built with capi,gpridge. The resolved flat JSON object
 * selects direct or gpridge through lineb.searchModel. GPRidge needs one
 * atomic number per mobile atom. The physical callback supplies all rate work. */
rginstanton_status_t rginstanton_lineb_solve_configured(const rginstanton_lineb_config_t *cfg,
                                       int64_t n_images, int64_t n_atoms,
                                       const double *positions,
                                       const double *atom_masses,
                                       int32_t molecular, double energy,
                                       int64_t max_steps, int64_t beads,
                                       rginstanton_surface_fn surface, void *user,
                                       double *optimized_positions,
                                       rginstanton_lineb_result_t *out, const double *endpoint_kappa, uint32_t options,
                                       rginstanton_lineb_counts_t *counts, int64_t *negative_modes, int64_t *modes,
                                       rginstanton_lineb_orbit_t *orbit, rginstanton_lineb_turning_t *turning,
                                       const double *image_hessian_step, rginstanton_lineb_rate_diagnostics_t *rate_diagnostics,
                 const char *resolved_fields_json, const int32_t *atomic_numbers, int64_t n_frozen,
                 const int32_t *frozen_atomic_numbers, const double *frozen_positions, rginstanton_lineb_search_diagnostics_t *search);

#define RGINSTANTON_HAS_LINEB_OPTIMIZER 1

#define RGINSTANTON_LINEB_METHOD_FIRE2 0
#define RGINSTANTON_LINEB_METHOD_FIRE 1
#define RGINSTANTON_LINEB_METHOD_LBFGS 2
#define RGINSTANTON_LINEB_METHOD_BB 3
#define RGINSTANTON_LINEB_METHOD_QUICKMIN 4
#define RGINSTANTON_LINEB_METHOD_ODE12R 5
#define RGINSTANTON_LINEB_METHOD_PROJECTED_VERLET 6

#define RGINSTANTON_LINEB_FIRE_VARIANT_RGMIN 0
#define RGINSTANTON_LINEB_FIRE_VARIANT_GUENOLE2020 1

/** Force-driven rgmin optimizer selection and method-specific parameters.
 * Initialize with rginstanton_lineb_optimizer_default before changing fields.
 * lbfgs_h0 = NaN leaves Nocedal-Wright scaling active; quickmin_adapt = -1
 * leaves rgmin's default adaptation setting unchanged (0 disables, 1 enables). */
typedef struct {
  rginstanton_version_t version;
  uint64_t flags;
  int32_t method;
  int32_t fire_variant;
  int64_t lbfgs_memory;
  double lbfgs_h0;
  int32_t quickmin_adapt;
  int32_t reserved;
} rginstanton_lineb_optimizer_t;

/** Fill out with FIRE 2.0 defaults (method = FIRE2, lbfgs_memory = 10,
 * lbfgs_h0 = NaN, fire_variant = RGMIN, quickmin_adapt = -1). */
rginstanton_status_t rginstanton_lineb_optimizer_default(rginstanton_lineb_optimizer_t *out);

/** Counted rate solve with explicit rgmin force-driven optimizer selection.
 * Passing NULL for optimizer uses the default FIRE 2.0 / options behavior. */
rginstanton_status_t rginstanton_lineb_solve_optimizer(const rginstanton_lineb_config_t *cfg,
                                       int64_t n_images, int64_t n_atoms,
                                       const double *positions,
                                       const double *atom_masses,
                                       int32_t molecular, double energy,
                                       int64_t max_steps, int64_t beads,
                                       rginstanton_surface_fn surface, void *user,
                                       double *optimized_positions,
                                       rginstanton_lineb_result_t *out, const double *endpoint_kappa, uint32_t options,
                                       rginstanton_lineb_counts_t *counts, int64_t *negative_modes, int64_t *modes,
                                       rginstanton_lineb_orbit_t *orbit, rginstanton_lineb_turning_t *turning,
                                       const double *image_hessian_step, rginstanton_lineb_rate_diagnostics_t *rate_diagnostics,
                                       const rginstanton_lineb_optimizer_t *optimizer);

/** Available when built with capi,gpridge. Configured solve with explicit
 * rgmin optimizer selection. */
rginstanton_status_t rginstanton_lineb_solve_configured_optimizer(const rginstanton_lineb_config_t *cfg,
                                       int64_t n_images, int64_t n_atoms,
                                       const double *positions,
                                       const double *atom_masses,
                                       int32_t molecular, double energy,
                                       int64_t max_steps, int64_t beads,
                                       rginstanton_surface_fn surface, void *user,
                                       double *optimized_positions,
                                       rginstanton_lineb_result_t *out, const double *endpoint_kappa, uint32_t options,
                                       rginstanton_lineb_counts_t *counts, int64_t *negative_modes, int64_t *modes,
                                       rginstanton_lineb_orbit_t *orbit, rginstanton_lineb_turning_t *turning,
                                       const double *image_hessian_step, rginstanton_lineb_rate_diagnostics_t *rate_diagnostics,
                                       const rginstanton_lineb_optimizer_t *optimizer,
                                       const char *resolved_fields_json, const int32_t *atomic_numbers, int64_t n_frozen,
                                       const int32_t *frozen_atomic_numbers, const double *frozen_positions,
                                       rginstanton_lineb_search_diagnostics_t *search);

/** Standard deviation of the noise in the energies that decided how finely the
 * last LI-NEB call of this thread measured its half period, in the unit of the
 * energies. NaN when that call met none or did not measure a path. */
#define RGINSTANTON_HAS_LINEB_ENERGY_NOISE 1
double rginstanton_lineb_energy_noise(void);

/** 1 when the last LI-NEB call of this thread gave a rate with molecular 0 on
 * the surface of a free molecule, and 0 otherwise. The energy then doesn't
 * change when the molecule moves or turns, log_rate_over_reactant counts these
 * six motions as vibrations and is wrong, and the call needs molecular 2. */
#define RGINSTANTON_HAS_LINEB_FREE_MOLECULE 1
int32_t rginstanton_lineb_free_molecule(void);

/** How many of the six motions of the whole molecule leave the energy as it
 * is, after a rate with molecular 0. More can be free where the names below
 * are empty. A smooth wall or a uniform field leaves some of them free, and
 * log_rate_over_reactant counts these as vibrations too. molecular 2 is not
 * for such a surface. */
#define RGINSTANTON_HAS_LINEB_FREE_MOTIONS 1
int32_t rginstanton_lineb_free_motions(void);
/** These motions in words, such as "moves along (1.00, 0.00, 0.00) and turns
 * about (0.00, 0.00, 1.00)". Empty when there are none, or when noise in the
 * forces hides their directions. Valid until the next LI-NEB call of this
 * thread. */
const char *rginstanton_lineb_free_motion_names(void);

/** Estimate of how far log_rate_over_reactant of the last LI-NEB call of this
 * thread is off because the band is not the orbit of its temperature, as a band
 * that has not converged on this surface, or because its Hessians have an error.
 * It holds the change of the action and of the prefactor when the ring takes two
 * steps to the orbit, rginstanton_lineb_log_rate_replica_error(), and
 * rginstanton_lineb_log_rate_hessian_error(). It is infinite where the band is
 * too far from the orbit to tell: RGINSTANTON_LINEB_RELAX_RING then takes the
 * rate from the orbit itself. Above about 0.5 the band needs more steps, or more
 * beads if it has converged, or the Hessians another step where most of it is
 * theirs. NaN without a rate, or where the fluctuations do not resolve the
 * estimate. The prefactor can take geometries beside the path, which rate_calls
 * counts.
 * A small value does not prove the rate right, because two steps may not reach
 * the orbit. */
#define RGINSTANTON_HAS_LINEB_LOG_RATE_PATH_ERROR 1
double rginstanton_lineb_log_rate_path_error(void);

/** The part of that estimate that comes from the Hessians: noise in the forces,
 * and a step of the differences that is too long. More steps of the band do not
 * help against it. The noise is twice its standard deviation, from how far the
 * Hessians are from symmetric, and the size of the shift below. Where noise could
 * turn a direction of the ring down, this direction counts 1.3 or more, and
 * rginstanton_lineb_path_error_is_lower_limit() is 1. The error of the
 * default step is taken out of the rate, and the size of this change counts here
 * where it is above the noise. For a given image_hessian_step above 1e-4 of the
 * length of the path, the Hessian in the middle of the path is measured once more
 * over twice the step, which rate_calls counts. Of Hessians that the caller gives
 * only the noise can be told, and from symmetric ones only for a molecule that
 * moves and turns freely.
 * NaN where it can't be told. */
#define RGINSTANTON_HAS_LINEB_LOG_RATE_HESSIAN_ERROR 1
double rginstanton_lineb_log_rate_hessian_error(void);

/** The part of that estimate that comes from the number of beads. A reactant
 * partition function with the same number of beads has nearly the same error from
 * the stiff vibrations that both share, so this part leaves ln k with it. NaN
 * where it can't be told. */
#define RGINSTANTON_HAS_LINEB_LOG_RATE_REPLICA_ERROR 1
double rginstanton_lineb_log_rate_replica_error(void);

/** What log_rate_over_reactant of the last LI-NEB call of this thread lost because
 * noise in the Hessians raises it on average, to the second order in the noise.
 * Its size also counts in that estimate. 0 below 1e-4, and where the noise is
 * too large to tell it: only the estimate holds it there. NaN without a rate. */
#define RGINSTANTON_HAS_LINEB_LOG_RATE_NOISE_SHIFT 1
double rginstanton_lineb_log_rate_noise_shift(void);

/** 1 when that estimate is only a lower limit, and 0 otherwise. It then leaves
 * out the change of the prefactor or the error of the image_hessian_step,
 * because the surface fails beside the path or the fluctuations do not resolve
 * them, the error of an odd number of beads, or noise in the Hessians hides how
 * stiff a direction of the ring is. */
#define RGINSTANTON_HAS_LINEB_PATH_ERROR_IS_LOWER_LIMIT 1
int32_t rginstanton_lineb_path_error_is_lower_limit(void);

/** What RGINSTANTON_LINEB_RELAX_RING did in the last LI-NEB call of this thread:
 * 1 when the rate is that of the relaxed ring, -1 when the ring did not relax and
 * the rate and its error are those of the band, and 0 without the option or
 * without a rate. */
#define RGINSTANTON_HAS_LINEB_RELAX_RING 1
int32_t rginstanton_lineb_ring_relaxed(void);
/** Why the ring did not relax, or an empty text. Valid until the next LI-NEB
 * call of this thread. */
const char *rginstanton_lineb_ring_kept_reason(void);

/** Evaluate the harmonic quantum TST rate on an already-converged path using
 * externally supplied Cartesian Hessians at a strictly increasing subset of
 * image indices `support_indices` (containing 0 and n_images - 1). `hessians`
 * holds `n_supports * dof * dof` row-major doubles (`dof = 3 * n_atoms`). Each
 * Hessian has the axes of its image in `positions`. The images of a molecule
 * need not be aligned with each other. Nothing here checks that the path has
 * converged: read rginstanton_lineb_log_rate_path_error() after the call. options
 * takes RGINSTANTON_LINEB_INTERPOLATED_FORCE_CLOCK, RGINSTANTON_LINEB_BATCH_SURFACE
 * and RGINSTANTON_LINEB_RELAX_RING. The last one takes the Hessians of the relaxed
 * ring from differences of the forces of surface. */
rginstanton_status_t rginstanton_lineb_rate_from_hessians(const rginstanton_lineb_config_t *cfg,
                                       int64_t n_images, int64_t n_atoms,
                                       const double *positions,
                                       const double *atom_masses,
                                       int32_t molecular, double energy,
                                       int64_t beads, int64_t n_supports,
                                       const int64_t *support_indices,
                                       const double *hessians,
                                       rginstanton_surface_fn surface, void *user,
                                       uint32_t options,
                                       rginstanton_lineb_result_t *out,
                                       int64_t *negative_modes, int64_t *modes);

#define RGINSTANTON_HAS_VIBRATION_LEVELS 1

/** Kinds of a coordinate of a vibration. */
typedef enum {
  /** From one end to the other. A wave ends there. */
  RGINSTANTON_COORDINATE_LINE = 0,
  /** An angle or another period: its end is its start again. */
  RGINSTANTON_COORDINATE_PERIODIC = 1,
  /** Distance from the origin of a plane, for a bend in two directions. The
   * potential depends on this distance only. */
  RGINSTANTON_COORDINATE_PLANE = 2
} rginstanton_coordinate_kind_t;

/** One coordinate. A plane goes from 0 to its radius. The mass of an angle is
 * its moment of inertia. */
typedef struct {
  int32_t kind;
  double from;
  double to;
  double mass;
} rginstanton_coordinate_t;

/** Write the energies of n_places places. Each has n_coordinates numbers,
 * row-major. An energy of INFINITY is a wall. */
typedef rginstanton_status_t (*rginstanton_potential_fn)(void *user, int64_t n_places,
                                                    int64_t n_coordinates,
                                                    const double *places, double *energies);

/** Start from rginstanton_vibration_options_default. */
typedef struct {
  /** Error at which the grid stops growing: an energy for levels, and in ln Q
   * for a partition function. 0 is 1e-9 of the height of each level above the
   * lowest energy, and 1e-6 for ln Q. */
  double tolerance;
  /** Part of a range that is taken off at each end, once and twice, to see what
   * the ends change (0.05). Where this says too little, a quarter and a
   * sixteenth of it come off at one end after the other. */
  double end_width;
  /** Largest part of the height of a level that the ends may change. A level
   * that they change more is refused (1e-4). */
  double end_error;
  /** Largest part of Q from such levels. The error of ln Q has it (0.01). */
  double end_weight;
  /** Most points of a grid (65536). */
  int64_t max_points;
  /** Most levels below the energy of a request (5000). */
  int64_t max_levels;
  /** Largest grid whose whole matrix is diagonalized (800). */
  int64_t dense_points;
  /** Nonzero keeps the waves of the levels (0). */
  int32_t states;
} rginstanton_vibration_options_t;

/**
 * A vibration in one to three coordinates. Units are the caller's, with hbar in
 * them. NULL options are the defaults. The potential is a function at places
 * that are chosen here, or without it the energies at the points of the grid
 * with counts, in the order of rginstanton_vibration_grid.
 */
typedef struct {
  int64_t n_coordinates;
  const rginstanton_coordinate_t *coordinates;
  double hbar;
  const rginstanton_vibration_options_t *options;
  rginstanton_potential_fn potential;
  void *user;
  const int64_t *counts;
  const double *energies;
} rginstanton_vibration_t;

/** One level. range_error is the part of the error from the ends. A momentum
 * above zero has two states, so its degeneracy is 2. */
typedef struct {
  double energy;
  double error;
  double range_error;
  int64_t momentum;
  int64_t degeneracy;
} rginstanton_vibration_level_t;

typedef struct {
  double value;
  double error;
  rginstanton_vibration_level_t ground;
  int64_t states;
  double end_weight;
  int64_t evaluations;
} rginstanton_log_partition_t;

typedef struct rginstanton_vibration_levels rginstanton_vibration_levels_t;
typedef struct rginstanton_vibration_density rginstanton_vibration_density_t;

rginstanton_status_t rginstanton_vibration_options_default(rginstanton_vibration_options_t *out);

/**
 * Levels of the lowest count states, or all below an energy. A level that
 * depends on an end of the range is RGINSTANTON_INVALID_PARAMETER, and
 * rginstanton_last_error names the end. out is NULL after a failure.
 */
rginstanton_status_t rginstanton_vibration_lowest(const rginstanton_vibration_t *vibration,
                                             int64_t count,
                                             rginstanton_vibration_levels_t **out);
rginstanton_status_t rginstanton_vibration_below(const rginstanton_vibration_t *vibration,
                                            double energy,
                                            rginstanton_vibration_levels_t **out);
void rginstanton_vibration_levels_free(rginstanton_vibration_levels_t *levels);
int64_t rginstanton_vibration_levels_len(const rginstanton_vibration_levels_t *levels);
/** Number of points of the last grid: the product of its counts. */
int64_t rginstanton_vibration_levels_points(const rginstanton_vibration_levels_t *levels);
/** Places where the potential was taken. */
int64_t rginstanton_vibration_levels_evaluations(const rginstanton_vibration_levels_t *levels);
/** out holds rginstanton_vibration_levels_len levels, in ascending order. */
rginstanton_status_t rginstanton_vibration_levels_copy(const rginstanton_vibration_levels_t *levels,
                                                  rginstanton_vibration_level_t *out);
/** counts holds a number for each coordinate. */
rginstanton_status_t
rginstanton_vibration_levels_counts(const rginstanton_vibration_levels_t *levels, int64_t *counts);
/** Waves with the norm one: a row for each point of the last grid and a column
 * for each level. They need the option states. */
rginstanton_status_t rginstanton_vibration_levels_waves(const rginstanton_vibration_levels_t *levels,
                                                   double *out);
/** The same at n_places other places, a row for each. */
rginstanton_status_t
rginstanton_vibration_levels_waves_at(const rginstanton_vibration_levels_t *levels, int64_t n_places,
                                    const double *places, double *out);
/** Elements <i|D|j> with a row for each of levels and a column for each of
 * others. Both have to be on one grid, which counts with energies gives them. D
 * has the value diagonal at each point. NULL gives the overlaps. */
rginstanton_status_t rginstanton_vibration_levels_elements(
    const rginstanton_vibration_levels_t *levels, const rginstanton_vibration_levels_t *others,
    const double *diagonal, double *out);

/**
 * ln Q of all levels at a temperature, with the energies on the scale of the
 * potential. A density that is not NULL receives the probability of each point
 * over its weight. Free it with rginstanton_vibration_density_free.
 */
rginstanton_status_t
rginstanton_vibration_log_partition(const rginstanton_vibration_t *vibration, double temperature,
                                  double boltzmann, rginstanton_log_partition_t *out,
                                  rginstanton_vibration_density_t **density);
int64_t rginstanton_vibration_density_points(const rginstanton_vibration_density_t *density);
/** The counts of its grid and the density at each point. Either can be NULL. */
rginstanton_status_t
rginstanton_vibration_density_copy(const rginstanton_vibration_density_t *density, int64_t *counts,
                                 double *values);
void rginstanton_vibration_density_free(rginstanton_vibration_density_t *density);

/**
 * Points of a product grid, a row for each and the last coordinate fastest, and
 * their weights in an integral. Either can be NULL. A plane has the weight r dr.
 */
rginstanton_status_t rginstanton_vibration_grid(int64_t n_coordinates,
                                           const rginstanton_coordinate_t *coordinates,
                                           const int64_t *counts, double *points,
                                           double *weights);
/** Kinetic energy between the points of one coordinate, count * count. It acts
 * on a wave times the roots of the weights. momentum counts in a plane only. */
rginstanton_status_t rginstanton_vibration_kinetic(const rginstanton_coordinate_t *coordinate,
                                              int64_t count, int64_t momentum, double hbar,
                                              double *out);
/** First derivative between the points of a line or a period, count * count. */
rginstanton_status_t rginstanton_vibration_derivative(const rginstanton_coordinate_t *coordinate,
                                                 int64_t count, double *out);

#ifdef __cplusplus
}
#endif
#endif
