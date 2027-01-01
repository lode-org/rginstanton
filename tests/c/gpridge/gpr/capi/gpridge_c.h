/* Stands in for the C header of GPRidge, in the version that the compiler is
 * given as GPR_C_ABI_MAJOR and GPR_C_ABI_MINOR. A function is declared from
 * the version on that has it in GPRidge. Major 3 stands for an unknown one and
 * declares them all. */
#ifndef STAND_IN_GPRIDGE_C_H
#define STAND_IN_GPRIDGE_C_H
#include <stddef.h>

#define SINCE(minor) (GPR_C_ABI_MAJOR != 1 || GPR_C_ABI_MINOR >= (minor))

typedef struct gpr_model *gpr_model_t;
typedef struct gpr_atoms *gpr_atoms_t;
typedef struct {
    const int *is_frozen, *atomic_nrs, *atom_types;
    const double *positions;
    double actdist_fro;
} gpr_atoms_config_t;
typedef struct {
    double sigma2, jitter_sigma2, prior_mu, tol_func, tol_sol;
    int max_iter;
} gpr_model_config_t;
enum { GPR_MODEL_GP };

#define GPR_ABI_CHECK() 0
gpr_atoms_config_t gpr_atoms_simple(int n);
gpr_atoms_t gpr_atoms_create(const gpr_atoms_config_t *config);
void gpr_atoms_destroy(gpr_atoms_t atoms);
gpr_model_config_t gpr_model_config_defaults(void);
gpr_model_t gpr_model_create(int kind);
int gpr_model_init(gpr_model_t model, const gpr_model_config_t *config, gpr_atoms_t atoms);
void gpr_model_destroy(gpr_model_t model);
int gpr_model_n_lengthscales(gpr_model_t model);
int gpr_model_get_lengthscales(gpr_model_t model, double *out);
int gpr_model_predict_batch(gpr_model_t model, const double *x, double *e, double *g,
                            double *var_e, double *var_g, int n, int dof);
int gpr_model_predict_hessian(gpr_model_t model, const double *x, double *h, int dof);

#if SINCE(11)
int gpr_model_predict_batch_checked(gpr_model_t model, const double *x, size_t nx, double *e,
                                    size_t ne, double *g, size_t ng, double *var_e, size_t nve,
                                    double *var_g, size_t nvg, int n, int dof);
#endif
#if SINCE(13)
int gpr_model_append_fixed_checked(gpr_model_t model, const double *x, size_t nx,
                                   const double *e, size_t ne, const double *g, size_t ng,
                                   int n, int dof);
#endif
#if SINCE(19)
int gpr_model_set_hssvd_backend(gpr_model_t model, int selection);
#endif
#if SINCE(20)
typedef struct {
    int unit;
} gpr_derivative_options_t;
typedef struct {
    size_t struct_size;
} gpr_derivative_report_t;
gpr_derivative_options_t gpr_derivative_options_defaults(void);
int gpr_model_posterior_variance_batch_checked(gpr_model_t model,
                                               const gpr_derivative_options_t *options,
                                               const double *x, size_t nx, int n, int dof,
                                               double *var_e, size_t nve, double *var_g,
                                               size_t nvg, gpr_derivative_report_t *report);
int gpr_model_mean_hessian_batch_checked(gpr_model_t model,
                                         const gpr_derivative_options_t *options,
                                         const double *x, size_t nx, int n, int dof, double *h,
                                         size_t nh, double *residuals, size_t nr,
                                         gpr_derivative_report_t *report);
int gpr_model_mean_hessian_action_batch_checked(gpr_model_t model,
                                                const gpr_derivative_options_t *options,
                                                const double *x, size_t nx, int n, int dof,
                                                const double *v, size_t nv, int n_right,
                                                double *hv, size_t nhv,
                                                gpr_derivative_report_t *report);
int gpr_model_hessian_trace_variance_checked(gpr_model_t model,
                                             const gpr_derivative_options_t *options,
                                             const double *x, size_t nx, int n, int dof,
                                             const double *a, size_t na, double *var, size_t nvar,
                                             gpr_derivative_report_t *report);
#endif
#if SINCE(27)
int gpr_model_posterior_covariance_batch_checked(gpr_model_t model,
                                                 const gpr_derivative_options_t *options,
                                                 const double *x, size_t nx, int n, int dof,
                                                 double *cov, size_t ncov,
                                                 gpr_derivative_report_t *report);
#endif
#endif
