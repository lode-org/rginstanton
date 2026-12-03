/* Compare measured LI paths on a radial Eckart barrier. The origin is a fixed atom. */
#include "rginstanton.h"
#include <inttypes.h>
#include <math.h>
#include <stdio.h>
#include <string.h>

static rginstanton_status_t barrier(void *context, rginstanton_surface_request_t *request) {
    int64_t *evaluations = context;
    *evaluations += request->n_images;
    for (int64_t i = 0; i < request->n_images; ++i) {
        const int dof = 3*(int)request->n_atoms;
        const double *q = request->positions + dof*i;
        double x[3];
        for (int k=0; k<3; ++k) x[k]=request->n_atoms==1 ? q[k] : q[3+k]-q[k];
        const double radius = hypot(hypot(x[0], x[1]), x[2]);
        const double s = radius - 3.0;
        const double energy = 1.0 / (cosh(s)*cosh(s));
        request->energies[i] = energy;
        for (int j = 0; j < 3; ++j) {
            const double g = -2.0*energy*tanh(s)*x[j]/radius;
            request->gradients[dof*i+j] = request->n_atoms==1 ? g : -g;
            if (request->n_atoms==2) request->gradients[dof*i+3+j] = g;
        }
    }
    return RGINSTANTON_OK;
}

int main(int argc, char **argv) {
    enum { images = 7 };
    const int mobile = argc==2 && strcmp(argv[1],"mobile")==0 ? 2 : 1;
    const double masses[2]={(double)mobile,(double)mobile}, origin[3]={0.,0.,0.};
    const int32_t z[2]={1,1};
    double seed[6*images]={0}, optimized[6*images];
    for (int i=0; i<images; ++i) {
        const double r=2.2+1.7*i/(images-1);
        seed[3*mobile*i]=mobile==1?r:-0.5*r;
        if (mobile==2) seed[6*i+3]=0.5*r;
    }
    rginstanton_lineb_config_t cfg;
    if (rginstanton_lineb_config_default(0.001,0.001,&cfg)!=RGINSTANTON_OK) return 1;
    const char *profiles[2]={"{\"lineb.searchModel\":\"direct\"}","{\"lineb.searchModel\":\"gpridge\",\"surrogateGp.maxIterations\":40,\"gpridge.bandExtensions.maxInnerIterations\":8}"};
    rginstanton_lineb_result_t runs[2];
    for (int arm=0; arm<2; ++arm) {
        int64_t measured=0;
        rginstanton_lineb_counts_t phases={0};
        rginstanton_lineb_search_diagnostics_t search={0};
        rginstanton_status_t status=rginstanton_lineb_solve_configured(&cfg,images,mobile,seed,masses,0,0.25,4000,0,barrier,&measured,optimized,&runs[arm],NULL,0,&phases,NULL,NULL,NULL,NULL,NULL,NULL,profiles[arm],z,2-mobile,z,origin,&search);
        if (status!=RGINSTANTON_OK) { fprintf(stderr,"%s: %s\n",rginstanton_status_name(status),rginstanton_last_error()); return 1; }
        printf("%s action %.12g temperature %.12g physical %" PRId64 " training %" PRId64 " audit %" PRId64 " fits %" PRId64 " predictions %" PRId64 " accepted %" PRId64 "\n",arm?"gpridge":"direct",runs[arm].action,runs[arm].temperature,measured,search.training_evaluations,search.audit_evaluations,search.model_fits,search.model_predictions,search.accepted_proposals);
        if (measured!=phases.seed+phases.optimizer+phases.preparation+phases.quadrature+phases.dynamics+phases.rate) return 2;
        if (arm && (search.training_rows!=images || search.model_fits!=1 || search.model_predictions==0 || search.proposal_iterations>8)) return 3;
    }
    if (fabs(runs[0].action-runs[1].action)>0.005 || fabs(runs[0].temperature-runs[1].temperature)>0.001) return 4;
    return 0;
}
