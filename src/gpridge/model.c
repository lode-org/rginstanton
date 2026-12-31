#if __has_include(<gpr/capi/gpridge_c.h>)
#include <gpr/capi/gpridge_c.h>
#else
#include <gpr/capi/gpr_optim_c.h>
#endif
#include <math.h>
#include <stddef.h>
#include <stdlib.h>

/* GPRidge counts additions to its C interface in the minor number and starts
 * it again at 0 with each major number, which stands for a changed layout or
 * signature. A minor number means nothing without its major number, and a
 * major number that this file does not know is no older library. */
#if !defined(GPR_C_ABI_MAJOR) || !defined(GPR_C_ABI_MINOR) || GPR_C_ABI_MAJOR < 1 || \
    GPR_C_ABI_MAJOR > 2
#error "rginstanton needs GPRidge with the C interface 1.x or 2.x: install such a GPRidge, or an rginstanton that knows this one"
#endif
#define GPR_HAS(major, minor)      \
    (GPR_C_ABI_MAJOR > (major) ||  \
     (GPR_C_ABI_MAJOR == (major) && GPR_C_ABI_MINOR >= (minor)))

#define TEXT_OF(number) #number
#define TEXT(number) TEXT_OF(number)
#define NEEDS(what, version, effect)                                                 \
    what " needs GPRidge with the C interface " version " or later, and this build " \
         "has " TEXT(GPR_C_ABI_MAJOR) "." TEXT(GPR_C_ABI_MINOR) effect

/* Why a function is missing, or NULL when the library has it. The numbers are
 * those of `Function` in mod.rs. */
const char *rginstanton_gp_missing(int function) {
    switch (function) {
#if !GPR_HAS(1, 19)
    case 0:
        return NEEDS("the choice of the Cholesky solver", "1.19",
                     ": models keep the solver that the library chooses");
#endif
#if !GPR_HAS(1, 13)
    case 1:
        return NEEDS("adding points without a refit", "1.13", ": every update refits the model");
#endif
#if !GPR_HAS(1, 20)
    case 2:
        return NEEDS("the product of a Hessian with a vector", "1.20",
                     ": `hessian_vector` returns `None`");
    case 3:
        return NEEDS("the variance of the trace of a Hessian", "1.20", "");
#endif
#if !GPR_HAS(1, 27)
    case 4:
        return NEEDS("a joint covariance", "1.27", "");
#endif
    default:
        return NULL;
    }
}

gpr_model_t rginstanton_gp_create(int n, const int *numbers, const int *types, const int *frozen,
                                  const double *positions, const double *parameters,
                                  int max_iterations, int prefer_cholesky,
                                  double active_frozen_radius) {
    if (GPR_ABI_CHECK() != 0) return NULL;
    gpr_atoms_config_t ac = gpr_atoms_simple(n);
    ac.is_frozen = frozen;
    ac.atomic_nrs = numbers;
    ac.atom_types = types;
    ac.positions = positions;
    if (isfinite(active_frozen_radius) && active_frozen_radius > 0.0) {
        ac.actdist_fro = active_frozen_radius;
    }
    gpr_atoms_t atoms = gpr_atoms_create(&ac);
    if (!atoms) return NULL;
    gpr_model_config_t cfg = gpr_model_config_defaults();
    if (isfinite(parameters[0])) cfg.sigma2 = parameters[0];
    if (isfinite(parameters[1])) cfg.jitter_sigma2 = parameters[1];
    if (isfinite(parameters[2])) cfg.prior_mu = parameters[2];
    if (isfinite(parameters[3])) cfg.tol_func = parameters[3];
    if (isfinite(parameters[4])) cfg.tol_sol = parameters[4];
    if (max_iterations > 0) cfg.max_iter = max_iterations;
    gpr_model_t model = gpr_model_create(GPR_MODEL_GP);
    int status = model ? gpr_model_init(model, &cfg, atoms) : -1;
    gpr_atoms_destroy(atoms);
    if (status != 0) {
        gpr_model_destroy(model);
        return NULL;
    }
#if GPR_HAS(1, 19)
    if (prefer_cholesky) {
        /* gpr_hssvd_backend_t: 2 selects the dense Cholesky posterior,
         * which supports O(n^2) rank-k bordered appends at fixed hyperparameters. */
        if (gpr_model_set_hssvd_backend(model, 2) != 0) {
            gpr_model_destroy(model);
            return NULL;
        }
    }
#else
    (void)prefer_cholesky;
#endif
    return model;
}

int rginstanton_gp_append_fixed(gpr_model_t model, const double *x, size_t nx, const double *e,
                                size_t ne, const double *g, size_t ng, int n_new, int dof) {
#if GPR_HAS(1, 13)
    return gpr_model_append_fixed_checked(model, x, nx, e, ne, g, ng, n_new, dof);
#else
    (void)model;
    (void)x;
    (void)nx;
    (void)e;
    (void)ne;
    (void)g;
    (void)ng;
    (void)n_new;
    (void)dof;
    return -10; /* GPR_ERR_UNSUPPORTED */
#endif
}

int rginstanton_gp_predict_batch(gpr_model_t model, const double *x, size_t nx, double *e,
                                 size_t ne, double *g, size_t ng, double *var_e, size_t nve,
                                 double *var_g, size_t nvg, int n_queries, int dof) {
#if GPR_HAS(1, 11)
    return gpr_model_predict_batch_checked(model, x, nx, e, ne, g, ng, var_e, nve, var_g, nvg,
                                           n_queries, dof);
#else
    (void)nx;
    (void)ne;
    (void)ng;
    (void)nve;
    (void)nvg;
    return gpr_model_predict_batch(model, x, e, g, var_e, var_g, n_queries, dof);
#endif
}

int rginstanton_gp_posterior_variance_batch(gpr_model_t model, const double *x, size_t nx,
                                            double *var_e, size_t nve, double *var_g, size_t nvg,
                                            int n_queries, int dof) {
#if GPR_HAS(1, 20)
    gpr_derivative_options_t opts = gpr_derivative_options_defaults();
    gpr_derivative_report_t rep = {0};
    rep.struct_size = sizeof(rep);
    return gpr_model_posterior_variance_batch_checked(model, &opts, x, nx, n_queries, dof, var_e,
                                                      nve, var_g, nvg, &rep);
#else
    double *tmp_e = (double *)calloc((size_t)n_queries, sizeof(double));
    double *tmp_g = (double *)calloc((size_t)n_queries * (size_t)dof, sizeof(double));
    if (!tmp_e || !tmp_g) {
        free(tmp_e);
        free(tmp_g);
        return -5;
    }
    int rc = rginstanton_gp_predict_batch(model, x, nx, tmp_e, (size_t)n_queries, tmp_g,
                                          (size_t)n_queries * (size_t)dof, var_e, nve, var_g, nvg,
                                          n_queries, dof);
    free(tmp_e);
    free(tmp_g);
    return rc;
#endif
}

int rginstanton_gp_mean_hessian_batch(gpr_model_t model, const double *x, size_t nx, double *h,
                                      size_t nh, int n_points, int dof) {
#if GPR_HAS(1, 20)
    gpr_derivative_options_t opts = gpr_derivative_options_defaults();
    gpr_derivative_report_t rep = {0};
    rep.struct_size = sizeof(rep);
    return gpr_model_mean_hessian_batch_checked(model, &opts, x, nx, n_points, dof, h, nh, NULL, 0,
                                                &rep);
#else
    (void)nx;
    (void)nh;
    const size_t stride = (size_t)dof * (size_t)dof;
    for (int i = 0; i < n_points; ++i) {
        int rc = gpr_model_predict_hessian(model, x + (size_t)i * (size_t)dof, h + (size_t)i * stride,
                                           dof);
        if (rc != 0) return rc;
    }
    return 0;
#endif
}

/* The products H(x_i) v_i at n_points points. */
int rginstanton_gp_mean_hessian_action(gpr_model_t model, const double *x, size_t nx,
                                       const double *v, size_t nv, double *hv, size_t nhv,
                                       int n_points, int dof) {
#if GPR_HAS(1, 20)
    gpr_derivative_options_t opts = gpr_derivative_options_defaults();
    gpr_derivative_report_t rep = {0};
    rep.struct_size = sizeof(rep);
    return gpr_model_mean_hessian_action_batch_checked(model, &opts, x, nx, n_points, dof, v, nv,
                                                       1, hv, nhv, &rep);
#else
    (void)model;
    (void)x;
    (void)nx;
    (void)v;
    (void)nv;
    (void)hv;
    (void)nhv;
    (void)n_points;
    (void)dof;
    return -10; /* GPR_ERR_UNSUPPORTED */
#endif
}

/* Covariance of all energies and gradients at n_points points: every energy
 * first, then component 0 of every gradient, and so on. */
int rginstanton_gp_posterior_covariance(gpr_model_t model, const double *x, size_t nx, double *cov,
                                        size_t ncov, int n_points, int dof) {
#if GPR_HAS(1, 27)
    gpr_derivative_options_t opts = gpr_derivative_options_defaults();
    gpr_derivative_report_t rep = {0};
    rep.struct_size = sizeof(rep);
    return gpr_model_posterior_covariance_batch_checked(model, &opts, x, nx, n_points, dof, cov,
                                                        ncov, &rep);
#else
    (void)model;
    (void)x;
    (void)nx;
    (void)cov;
    (void)ncov;
    (void)n_points;
    (void)dof;
    return -10; /* GPR_ERR_UNSUPPORTED */
#endif
}

/* The number of length scales of the kernel, one for all pairs of species or
 * one for each. They are written when `out` has room for them. */
int rginstanton_gp_length_scales(gpr_model_t model, double *out, int room) {
    int count = gpr_model_n_lengthscales(model);
    if (count > room) return count;
    return gpr_model_get_lengthscales(model, out) == 0 ? count : -1;
}

int rginstanton_gp_hessian_trace_variance(gpr_model_t model, const double *x, size_t nx,
                                          const double *a, size_t na, double *var_out,
                                          size_t n_var, int n_points, int dof) {
#if GPR_HAS(1, 20)
    gpr_derivative_options_t opts = gpr_derivative_options_defaults();
    gpr_derivative_report_t rep = {0};
    rep.struct_size = sizeof(rep);
    return gpr_model_hessian_trace_variance_checked(model, &opts, x, nx, n_points, dof, a, na,
                                                    var_out, n_var, &rep);
#else
    (void)model;
    (void)x;
    (void)nx;
    (void)a;
    (void)na;
    (void)var_out;
    (void)n_var;
    (void)n_points;
    (void)dof;
    return -10; /* GPR_ERR_UNSUPPORTED */
#endif
}
