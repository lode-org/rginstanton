// Rounds of a search for a band on a model of its surface, and the choice of
// the nodes to measure.
//
// The header of the search includes the molecular model of GPRidge, so this
// program needs its complete source tree. The models used here are its own,
// and nothing has to be linked.
#include <cmath>
#include <limits>

#include "emit.hpp"
#include "gpr/quantum/GPBandNodeAcquisition.h"
#include "gpr/quantum/GPLineIntegralNEB.h"
#include "process.hpp"

using namespace gpr::quantum;
using V = Eigen::VectorXd;
using Band = std::vector<V>;
using Values = std::vector<PotentialEvaluation>;

namespace {
// The bent valley of `bands.cpp`.
PotentialEvaluation bent(const V &q)
{
    const double s = 1. / std::cosh(q[0]), off = q[1] - .3 * q[0] * q[0];
    return {s * s + 2. * off * off,
            (V(2) << -2. * s * s * std::tanh(q[0]) - 2.4 * q[0] * off, 4. * off)
                .finished()};
}
Values measure(const Band &points)
{
    Values out;
    for (const auto &p: points) out.push_back(bent(p));
    return out;
}

// The surface as its own model.
struct Itself {
    void refit(const Band &, const Values &) {}
    Values evaluate(const Band &points) { return measure(points); }
};

template <class Model>
void search(const std::string &key, Model model, double tolerance,
            std::size_t rounds)
{
    Band seed;
    for (int j = 0; j < 9; ++j)
        seed.push_back((V(2) << -1. + .25 * j, .05 * j).finished());
    GPLineIntegralNEBOptions options;
    options.path.energy = .3;
    options.path.spring = 1.5;
    options.path.contour = 4.;
    options.path.contourRight = 6.;
    options.path.forceTolerance = tolerance;
    options.path.energyTolerance = 1e-11;
    options.path.action = LineIntegralAction::LinearPotential;
    options.innerIterations = 200000;
    options.maximumOuterIterations = rounds;
    std::vector<double> evaluations, actions, forces;
    const auto found = optimizeGPLineIntegralNEB(
        seed, measure, model, options,
        [&](const GPLineIntegralNEBResult &result) {
            evaluations.push_back(double(result.native.evaluations));
            actions.push_back(result.native.state.abbreviatedAction);
            forces.push_back(result.native.state.maximumForce);
        });
    ::emit(key + ".seed", seed);
    ::emit(key + ".force_tolerance", tolerance);
    ::emit(key + ".rounds", double(rounds));
    ::emit(key + ".converged", double(found.native.converged));
    ::emit(key + ".fits", double(found.refits));
    ::emit(key + ".evaluations", evaluations);
    ::emit(key + ".actions", actions);
    ::emit(key + ".forces", forces);
    ::emit(key + ".path", found.native.path);
}

void nodes()
{
    // A path that returns along itself, with rounding on the way back.
    Band path;
    for (const double t: {0., .4, 1.1, 1.7, 1.1, .4, 0.})
        path.push_back((V(2) << std::sin(t), t * t).finished());
    for (std::size_t j = 4; j < path.size(); ++j)
        path[j] *= 1. + 3 * std::numeric_limits<double>::epsilon();
    const std::vector<double> variances{.3, .8, .2, .6, .21, .79, .3};
    const V weights = (V(7) << .5, 1.1, .9, 1.3, .9, 1.1, .5).finished();
    const Band measured{path[0], (V(2) << .3, .3).finished()};
    ::emit("nodes.path", path);
    ::emit("nodes.variances", variances);
    ::emit("nodes.weights", weights);
    ::emit("nodes.measured", measured);
    std::vector<double> found, scores;
    for (const auto &node:
         selectGPBandNodes(path, variances, weights, measured, 9)) {
        found.push_back(double(node.node));
        scores.push_back(node.forceVariance);
    }
    ::emit("nodes.found", found);
    ::emit("nodes.scores", scores);
}
}  // namespace

int main()
{
    search("itself", Itself{}, 1e-10, 64);
    const Process process{3., 1.2, 1e-10};
    ::emit("process.controls",
           std::vector<double>{process.amplitude, process.length,
                               process.noise});
    search("process", process, 1e-9, 3);
    nodes();
}
