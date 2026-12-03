#if __has_include(<gpr/capi/gpridge_c.h>)
#include <gpr/capi/gpridge_c.h>
#else
#include <gpr/capi/gpr_optim_c.h>
#endif
#include <math.h>
#include <stddef.h>

/* The installed C header determines both configuration layouts. */
gpr_model_t rginstanton_gp_create(int n, const int *numbers, const int *types, const int *frozen,
                                  const double *positions, const double *parameters, int max_iterations) {
    if (GPR_ABI_CHECK() != 0) return NULL;
    gpr_atoms_config_t ac = gpr_atoms_simple(n);
    ac.is_frozen = frozen;
    ac.atomic_nrs = numbers;
    ac.atom_types = types;
    ac.positions = positions;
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
    if (status != 0) { gpr_model_destroy(model); return NULL; }
    return model;
}
