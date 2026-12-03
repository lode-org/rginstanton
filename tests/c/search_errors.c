#include "rginstanton.h"
#include <assert.h>
#include <math.h>
#include <stddef.h>
#include <stdio.h>

struct provider { int rows, fail_at; };

static rginstanton_status_t surface(void *context, rginstanton_surface_request_t *req) {
    struct provider *ledger = context;
    for (int i = 0; i < req->n_images; ++i) {
        if (++ledger->rows == ledger->fail_at) return RGINSTANTON_SURFACE_FAILED;
        const double *x = req->positions + 6*i;
        double *gradient = req->gradients + 6*i;
        const double r = x[3] - x[0];
        const double t = tanh(r - 3.);
        req->energies[i] = 1. - t*t;
        for (int j=0; j<6; ++j) gradient[j] = 0.;
        gradient[0] = 2.*req->energies[i]*t;
        gradient[3] = -gradient[0];
    }
    return RGINSTANTON_OK;
}

static void check(const char *fields, int frozen, int fail_at, int train, int audit) {
    const int32_t numbers[2] = {1, 1};
    const double masses[2] = {2., 2.};
    double seed[42] = {0}, optimized[42];
    for (int i=0; i<7; ++i) {
        const double r = 2.2 + i*1.7/6.;
        seed[i*6] = -.5*r;
        seed[i*6+3] = .5*r;
    }
    struct provider ledger = {0, fail_at};
    rginstanton_lineb_config_t cfg;
    assert(rginstanton_lineb_config_default(.001,.001,&cfg) == RGINSTANTON_OK);
    rginstanton_lineb_result_t result;
    rginstanton_lineb_counts_t phases = {.rate=33};
    rginstanton_lineb_search_diagnostics_t search = {.accepted_proposals=99};
    int64_t negative = 11, modes = 22;
    rginstanton_status_t rc = rginstanton_lineb_solve_configured(
        &cfg, 7, 2, seed, masses, 0, .25, 300, 0, surface, &ledger, optimized, &result,
        NULL, RGINSTANTON_LINEB_BATCH_SURFACE, &phases, &negative, &modes, NULL, NULL, NULL, NULL,
        fields, numbers, frozen, NULL, NULL, &search);
    assert(rc != RGINSTANTON_OK && *rginstanton_last_error());
    assert(negative == -1 && modes == -1 && phases.rate == 0 && search.accepted_proposals == 0);
    assert(ledger.rows == fail_at);
    assert(search.training_evaluations == train && search.audit_evaluations == audit);
    assert(phases.seed + phases.optimizer == ledger.rows);
    if (fail_at) assert(result.optimizer_calls == ledger.rows);
}

int main(void) {
    const char *profile = "{\"lineb.searchModel\":\"gpridge\",\"surrogateGp.maxIterations\":40,\"gpridge.bandExtensions.maxInnerIterations\":8}";
    check(NULL, 0, 0, 0, 0);
    check("{", 0, 0, 0, 0);
    check(profile, -1, 0, 0, 0);
    check(profile, 0, 5, 2, 0);
    check(profile, 0, 12, 7, 2);
    puts("RGINSTANTON_GP_FAILURE_COUNTS_OK");
}
