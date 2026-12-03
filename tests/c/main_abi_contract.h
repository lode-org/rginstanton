#include <stddef.h>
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
} abi46_rginstanton_lineb_config_t;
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
} abi46_rginstanton_lineb_result_t;
typedef rginstanton_status_t (*abi46_signature_rginstanton_lineb_config_default)(
    double opt_tol, double perp_tol, rginstanton_lineb_config_t *out);
typedef rginstanton_status_t (*abi46_signature_rginstanton_lineb_solve)(
    const rginstanton_lineb_config_t *cfg, int64_t n_images, int64_t n_atoms,
    const double *positions, const double *atom_masses, int32_t molecular,
    double energy, int64_t max_steps, int64_t beads, rginstanton_surface_fn surface,
    void *user, double *optimized_positions, rginstanton_lineb_result_t *out);
_Static_assert(RGINSTANTON_LINEB_LINEAR_SEED == (1u << 0), "lineb flag bit 0");
_Static_assert(RGINSTANTON_LINEB_ENDPOINT_CONVERGENCE == (1u << 1), "lineb flag bit 1");
_Static_assert(RGINSTANTON_LINEB_PROJECTED_VERLET == (1u << 2), "lineb flag bit 2");
_Static_assert(RGINSTANTON_LINEB_MASSES_MOLECULE_ADJACENT == 2, "lineb neighbour alignment mode");
_Static_assert(RGINSTANTON_LINEB_INTERPOLATED_FORCE_CLOCK == (1u << 3), "lineb flag bit 3");
_Static_assert(RGINSTANTON_LINEB_INTERPOLATED_HESSIAN == (1u << 4), "lineb flag bit 4");
_Static_assert(sizeof(rginstanton_lineb_config_t) == sizeof(abi46_rginstanton_lineb_config_t), "rginstanton_lineb_config_t size");
_Static_assert(_Alignof(rginstanton_lineb_config_t) == _Alignof(abi46_rginstanton_lineb_config_t), "rginstanton_lineb_config_t alignment");
_Static_assert(offsetof(rginstanton_lineb_config_t, opt_tol) == offsetof(abi46_rginstanton_lineb_config_t, opt_tol), "rginstanton_lineb_config_t.opt_tol");
_Static_assert(offsetof(rginstanton_lineb_config_t, perp_tol) == offsetof(abi46_rginstanton_lineb_config_t, perp_tol), "rginstanton_lineb_config_t.perp_tol");
_Static_assert(offsetof(rginstanton_lineb_config_t, spring) == offsetof(abi46_rginstanton_lineb_config_t, spring), "rginstanton_lineb_config_t.spring");
_Static_assert(offsetof(rginstanton_lineb_config_t, endpoint_scale) == offsetof(abi46_rginstanton_lineb_config_t, endpoint_scale), "rginstanton_lineb_config_t.endpoint_scale");
_Static_assert(offsetof(rginstanton_lineb_config_t, time_step) == offsetof(abi46_rginstanton_lineb_config_t, time_step), "rginstanton_lineb_config_t.time_step");
_Static_assert(offsetof(rginstanton_lineb_config_t, max_move) == offsetof(abi46_rginstanton_lineb_config_t, max_move), "rginstanton_lineb_config_t.max_move");
_Static_assert(offsetof(rginstanton_lineb_config_t, turning_width) == offsetof(abi46_rginstanton_lineb_config_t, turning_width), "rginstanton_lineb_config_t.turning_width");
_Static_assert(offsetof(rginstanton_lineb_config_t, hbar) == offsetof(abi46_rginstanton_lineb_config_t, hbar), "rginstanton_lineb_config_t.hbar");
_Static_assert(offsetof(rginstanton_lineb_config_t, boltzmann) == offsetof(abi46_rginstanton_lineb_config_t, boltzmann), "rginstanton_lineb_config_t.boltzmann");
_Static_assert(offsetof(rginstanton_lineb_config_t, quadrature_pairs) == offsetof(abi46_rginstanton_lineb_config_t, quadrature_pairs), "rginstanton_lineb_config_t.quadrature_pairs");
_Static_assert(sizeof(rginstanton_lineb_result_t) == sizeof(abi46_rginstanton_lineb_result_t), "rginstanton_lineb_result_t size");
_Static_assert(_Alignof(rginstanton_lineb_result_t) == _Alignof(abi46_rginstanton_lineb_result_t), "rginstanton_lineb_result_t alignment");
_Static_assert(offsetof(rginstanton_lineb_result_t, action) == offsetof(abi46_rginstanton_lineb_result_t, action), "rginstanton_lineb_result_t.action");
_Static_assert(offsetof(rginstanton_lineb_result_t, half_period) == offsetof(abi46_rginstanton_lineb_result_t, half_period), "rginstanton_lineb_result_t.half_period");
_Static_assert(offsetof(rginstanton_lineb_result_t, half_period_dynamics) == offsetof(abi46_rginstanton_lineb_result_t, half_period_dynamics), "rginstanton_lineb_result_t.half_period_dynamics");
_Static_assert(offsetof(rginstanton_lineb_result_t, temperature) == offsetof(abi46_rginstanton_lineb_result_t, temperature), "rginstanton_lineb_result_t.temperature");
_Static_assert(offsetof(rginstanton_lineb_result_t, temperature_dynamics) == offsetof(abi46_rginstanton_lineb_result_t, temperature_dynamics), "rginstanton_lineb_result_t.temperature_dynamics");
_Static_assert(offsetof(rginstanton_lineb_result_t, log_rate_over_reactant) == offsetof(abi46_rginstanton_lineb_result_t, log_rate_over_reactant), "rginstanton_lineb_result_t.log_rate_over_reactant");
_Static_assert(offsetof(rginstanton_lineb_result_t, iterations) == offsetof(abi46_rginstanton_lineb_result_t, iterations), "rginstanton_lineb_result_t.iterations");
_Static_assert(offsetof(rginstanton_lineb_result_t, optimizer_calls) == offsetof(abi46_rginstanton_lineb_result_t, optimizer_calls), "rginstanton_lineb_result_t.optimizer_calls");
_Static_assert(offsetof(rginstanton_lineb_result_t, measure_calls) == offsetof(abi46_rginstanton_lineb_result_t, measure_calls), "rginstanton_lineb_result_t.measure_calls");
_Static_assert(offsetof(rginstanton_lineb_result_t, dynamics_calls) == offsetof(abi46_rginstanton_lineb_result_t, dynamics_calls), "rginstanton_lineb_result_t.dynamics_calls");
_Static_assert(offsetof(rginstanton_lineb_result_t, rate_calls) == offsetof(abi46_rginstanton_lineb_result_t, rate_calls), "rginstanton_lineb_result_t.rate_calls");
_Static_assert(_Generic(&rginstanton_lineb_config_default, abi46_signature_rginstanton_lineb_config_default: 1, default: 0), "rginstanton_lineb_config_default signature");
_Static_assert(_Generic(&rginstanton_lineb_solve, abi46_signature_rginstanton_lineb_solve: 1, default: 0), "rginstanton_lineb_solve signature");
