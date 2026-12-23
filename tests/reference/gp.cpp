// Rounds of a search for a band on a model of its surface, and the choice of
// the nodes to measure.
//
// The header of the search includes the molecular model of GPRidge, so this
// program needs its complete source tree. The models used here are its own,
// and nothing has to be linked.
#include <Eigen/Cholesky>
#include <algorithm>
#include <cmath>

#include "emit.hpp"
#include "gpr/quantum/GPBandNodeAcquisition.h"
#include "gpr/quantum/GPLineIntegralNEB.h"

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

// A Gaussian process on energies and gradients with the covariance
// s^2 exp(-|x - y|^2 / (2 l^2)) of two energies. The noise of a datum is
// given in units of its variance.
struct Process {
    double amplitude, length, noise;
    Band points;
    V weights;

    // Datum 0 is the energy, datum c + 1 the derivative along c.
    double covariance(const V &x, Eigen::Index a, const V &y,
                      Eigen::Index b) const
    {
        const double square = length * length;
        const double k = amplitude * amplitude *
                         std::exp(-.5 * (x - y).squaredNorm() / square);
        const auto r = [&](Eigen::Index c) {
            return (x[c - 1] - y[c - 1]) / square;
        };
        if (a == 0 && b == 0) return k;
        if (a == 0) return k * r(b);
        if (b == 0) return -k * r(a);
        return k * ((a == b ? 1. / square : 0.) - r(a) * r(b));
    }
    void refit(const Band &q, const Values &values)
    {
        points.clear();
        std::vector<double> data;
        for (std::size_t j = 0; j < q.size(); ++j) {
            if (std::any_of(points.begin(), points.end(), [&](const V &p) {
                    return (p - q[j]).cwiseAbs().maxCoeff() < 1e-9 * length;
                }))
                continue;
            points.push_back(q[j]);
            data.push_back(values[j].energy);
            for (Eigen::Index c = 0; c < q[j].size(); ++c)
                data.push_back(values[j].gradient[c]);
        }
        const auto size = points.front().size() + 1;
        const auto n = static_cast<Eigen::Index>(data.size());
        Eigen::MatrixXd k(n, n);
        for (Eigen::Index i = 0; i < n; ++i)
            for (Eigen::Index j = 0; j < n; ++j)
                k(i, j) =
                    covariance(points[static_cast<std::size_t>(i / size)],
                               i % size,
                               points[static_cast<std::size_t>(j / size)],
                               j % size) *
                    (i == j ? 1. + noise : 1.);
        weights = k.llt().solve(Eigen::Map<const V>(data.data(), n));
    }
    Values evaluate(const Band &q) const
    {
        Values out;
        for (const auto &x: q) {
            V datum = V::Zero(x.size() + 1);
            for (Eigen::Index a = 0; a < datum.size(); ++a)
                for (Eigen::Index j = 0; j < weights.size(); ++j)
                    datum[a] +=
                        weights[j] *
                        covariance(x, a,
                                   points[static_cast<std::size_t>(
                                       j / datum.size())],
                                   j % datum.size());
            out.push_back({datum[0], datum.tail(x.size())});
        }
        return out;
    }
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
    const Process process{3., 1.2, 1e-10, {}, {}};
    ::emit("process.controls",
           std::vector<double>{process.amplitude, process.length,
                               process.noise});
    search("process", process, 1e-9, 3);
    nodes();
}
