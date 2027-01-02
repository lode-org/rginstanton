/* Prints what every function of src/gpridge/model.c does with the stand-in
 * header: its name, its status and the function of GPRidge that it reached,
 * then the reasons that it gives for what is missing. */
#include "model.c"
#include <stdio.h>

static const char *reached = "nothing";
static double object;

static int reach(const char *name) {
    reached = name;
    return 0;
}

gpr_atoms_config_t gpr_atoms_simple(int n) {
    (void)n;
    return (gpr_atoms_config_t){0};
}
gpr_atoms_t gpr_atoms_create(const gpr_atoms_config_t *config) {
    (void)config;
    return (gpr_atoms_t)(void *)&object;
}
void gpr_atoms_destroy(gpr_atoms_t atoms) { (void)atoms; }
gpr_model_config_t gpr_model_config_defaults(void) { return (gpr_model_config_t){0}; }
gpr_model_t gpr_model_create(int kind) {
    (void)kind;
    return (gpr_model_t)(void *)&object;
}
int gpr_model_init(gpr_model_t model, const gpr_model_config_t *config, gpr_atoms_t atoms) {
    (void)model, (void)config, (void)atoms;
    return 0;
}
void gpr_model_destroy(gpr_model_t model) { (void)model; }
int gpr_model_n_lengthscales(gpr_model_t model) { return (void)model, 1; }
int gpr_model_get_lengthscales(gpr_model_t model, double *out) {
    (void)model, (void)out;
    return 0;
}
int gpr_model_predict_batch(gpr_model_t model, const double *x, double *e, double *g,
                            double *var_e, double *var_g, int n, int dof) {
    (void)model, (void)x, (void)e, (void)g, (void)var_e, (void)var_g, (void)n, (void)dof;
    return reach("predict_batch");
}
int gpr_model_predict_hessian(gpr_model_t model, const double *x, double *h, int dof) {
    (void)model, (void)x, (void)h, (void)dof;
    return reach("predict_hessian");
}
#if SINCE(11)
int gpr_model_predict_batch_checked(gpr_model_t model, const double *x, size_t nx, double *e,
                                    size_t ne, double *g, size_t ng, double *var_e, size_t nve,
                                    double *var_g, size_t nvg, int n, int dof) {
    (void)model, (void)x, (void)nx, (void)e, (void)ne, (void)g, (void)ng, (void)var_e;
    (void)nve, (void)var_g, (void)nvg, (void)n, (void)dof;
    return reach("predict_batch_checked");
}
#endif
#if SINCE(13)
int gpr_model_append_fixed_checked(gpr_model_t model, const double *x, size_t nx,
                                   const double *e, size_t ne, const double *g, size_t ng,
                                   int n, int dof) {
    (void)model, (void)x, (void)nx, (void)e, (void)ne, (void)g, (void)ng, (void)n, (void)dof;
    return reach("append_fixed_checked");
}
#endif
#if SINCE(19)
static int refuse_solver;
int gpr_model_set_hssvd_backend(gpr_model_t model, int selection) {
    (void)model, (void)selection;
    reach("set_hssvd_backend");
    return refuse_solver;
}
#endif
#if SINCE(20)
gpr_derivative_options_t gpr_derivative_options_defaults(void) {
    return (gpr_derivative_options_t){0};
}
int gpr_model_posterior_variance_batch_checked(gpr_model_t model,
                                               const gpr_derivative_options_t *options,
                                               const double *x, size_t nx, int n, int dof,
                                               double *var_e, size_t nve, double *var_g,
                                               size_t nvg, gpr_derivative_report_t *report) {
    (void)model, (void)options, (void)x, (void)nx, (void)n, (void)dof, (void)var_e, (void)nve;
    (void)var_g, (void)nvg, (void)report;
    return reach("posterior_variance_batch_checked");
}
int gpr_model_mean_hessian_batch_checked(gpr_model_t model,
                                         const gpr_derivative_options_t *options,
                                         const double *x, size_t nx, int n, int dof, double *h,
                                         size_t nh, double *residuals, size_t nr,
                                         gpr_derivative_report_t *report) {
    (void)model, (void)options, (void)x, (void)nx, (void)n, (void)dof, (void)h, (void)nh;
    (void)residuals, (void)nr, (void)report;
    return reach("mean_hessian_batch_checked");
}
int gpr_model_mean_hessian_action_batch_checked(gpr_model_t model,
                                                const gpr_derivative_options_t *options,
                                                const double *x, size_t nx, int n, int dof,
                                                const double *v, size_t nv, int n_right,
                                                double *hv, size_t nhv,
                                                gpr_derivative_report_t *report) {
    (void)model, (void)options, (void)x, (void)nx, (void)n, (void)dof, (void)v, (void)nv;
    (void)n_right, (void)hv, (void)nhv, (void)report;
    return reach("mean_hessian_action_batch_checked");
}
int gpr_model_hessian_trace_variance_checked(gpr_model_t model,
                                             const gpr_derivative_options_t *options,
                                             const double *x, size_t nx, int n, int dof,
                                             const double *a, size_t na, double *var, size_t nvar,
                                             gpr_derivative_report_t *report) {
    (void)model, (void)options, (void)x, (void)nx, (void)n, (void)dof, (void)a, (void)na;
    (void)var, (void)nvar, (void)report;
    return reach("hessian_trace_variance_checked");
}
#endif
#if SINCE(27)
int gpr_model_posterior_covariance_batch_checked(gpr_model_t model,
                                                 const gpr_derivative_options_t *options,
                                                 const double *x, size_t nx, int n, int dof,
                                                 double *cov, size_t ncov,
                                                 gpr_derivative_report_t *report) {
    (void)model, (void)options, (void)x, (void)nx, (void)n, (void)dof, (void)cov, (void)ncov;
    (void)report;
    return reach("posterior_covariance_batch_checked");
}
#endif

static void show(const char *name, int status) {
    printf("%s %d %s\n", name, status, reached);
    reached = "nothing";
}

int main(void) {
    const int one = 1;
    const double in[5] = {0};
    double out[4] = {0};
    gpr_model_t model = rginstanton_gp_create(1, &one, &one, &one, in, in, 0, 1, 0.0);
    show("solver", model ? 0 : -1);
    show("append", rginstanton_gp_append_fixed(model, in, 1, in, 1, in, 1, 1, 1));
    show("product", rginstanton_gp_mean_hessian_action(model, in, 1, in, 1, out, 1, 1, 1));
    show("trace", rginstanton_gp_hessian_trace_variance(model, in, 1, in, 1, out, 1, 1, 1));
    show("covariance", rginstanton_gp_posterior_covariance(model, in, 1, out, 4, 1, 1));
    show("predict", rginstanton_gp_predict_batch(model, in, 1, out, 1, out, 1, out, 1, out, 1, 1, 1));
    show("variance", rginstanton_gp_posterior_variance_batch(model, in, 1, out, 1, out, 1, 1, 1));
    show("hessian", rginstanton_gp_mean_hessian_batch(model, in, 1, out, 1, 1, 1));
#if SINCE(19)
    refuse_solver = -1;
    if (rginstanton_gp_create(1, &one, &one, &one, in, in, 0, 1, 0.0)) return 1;
#endif
    for (int function = 0; function < 5; ++function) {
        const char *reason = rginstanton_gp_missing(function);
        printf("%d %s\n", function, reason ? reason : "-");
    }
    return 0;
}
