// Forces on a band at fixed energy, their helpers and three stationary bands.
#include <cmath>
#include <functional>

#include "emit.hpp"
#include "gpr/quantum/LineIntegralNEB.h"
#include "gpr/quantum/LineIntegralString.h"

using namespace gpr::quantum;
using V = Eigen::VectorXd;
using Band = std::vector<V>;
using Values = std::vector<PotentialEvaluation>;

namespace {
const double energy = .1, planck = .7;

// A curved band of three coordinates with uneven links.
Band curve(std::size_t n)
{
    Band out;
    for (std::size_t j = 0; j < n; ++j) {
        const double t = double(j);
        out.push_back((V(3) << -1.2 + .4 * t + .05 * std::sin(2 * t),
                       .3 * std::cos(.7 * t), .04 * t * t)
                          .finished());
    }
    return out;
}
// Any energies and gradients: a force depends on nothing else.
Values sample(const std::vector<double> &energies)
{
    Values out;
    for (std::size_t j = 0; j < energies.size(); ++j) {
        V gradient(3);
        for (Eigen::Index c = 0; c < 3; ++c)
            gradient[c] = .4 * std::sin(1.3 * double(j) + .9 * double(c) + .2) +
                          .1 * double(c + 1);
        out.push_back({energies[j], gradient});
    }
    return out;
}
void write(const std::string &key, const Band &q, const Values &values)
{
    std::vector<double> energies;
    Band gradients;
    for (const auto &v: values) {
        energies.push_back(v.energy);
        gradients.push_back(v.gradient);
    }
    ::emit(key + ".path", q);
    ::emit(key + ".energies", energies);
    ::emit(key + ".gradients", gradients);
}
void write(const std::string &key, const LineIntegralNEBState &state)
{
    ::emit(key + ".action", state.abbreviatedAction);
    ::emit(key + ".action_force", state.actionForce);
    ::emit(key + ".force", state.force);
    ::emit(key + ".transverse_sum", state.transverseForceSum);
    ::emit(key + ".endpoint_error", state.endpointEnergyError);
    ::emit(key + ".enters", double(state.turningOrientationsQualified));
}

void forces()
{
    const Band q = curve(7);
    const double spring = 1.7, first = 3.1, last = 5.3;
    const Values barrier = sample({.08, .35, .8, 1.3, .9, .4, .13});
    write("barrier", q, barrier);
    for (const auto action: {LineIntegralAction::MomentumTrapezoid,
                             LineIntegralAction::LinearPotential}) {
        const std::string key =
            action == LineIntegralAction::MomentumTrapezoid ? "trapezoid"
                                                            : "linear";
        const auto state = evaluateLineIntegralNEB(
            q, barrier, energy, spring, first, planck, action, false, last);
        write("nudged." + key, state);
        LineIntegralNEBOptions options;
        options.energy = energy;
        options.hbar = planck;
        options.geometricPreconditioning = true;
        ::emit("nudged." + key + ".scaled",
               lineIntegralSearchForces(q, barrier, state, options));
    }
    // The string gives both ends no weight, so they lie at or below E here.
    const Values turning = sample({.08, .35, .8, 1.3, .9, .4, .1});
    write("turning", q, turning);
    for (const auto action: {LineIntegralAction::MomentumTrapezoid,
                             LineIntegralAction::LinearPotential}) {
        const std::string key =
            action == LineIntegralAction::MomentumTrapezoid ? "trapezoid"
                                                            : "linear";
        write("string." + key,
              evaluateLineIntegralString(q, turning, energy, spring, first,
                                         planck, action));
    }
}

// Rising energies: every tangent then belongs to the link that starts at its
// node. One interior image lies below E and one within the cutoff above it.
void smoothed()
{
    const Band q = curve(7);
    const Values rising = sample({.02, .09, .10005, .3, .7, 1.1, 1.5});
    write("rising", q, rising);
    write("smoothed", evaluateLineIntegralNEB(
                          q, rising, energy, 1.7, 3.1, planck,
                          LineIntegralAction::MomentumTrapezoid, true, 5.3));
    for (std::size_t order = 1; order <= 4; ++order) {
        auto tangents = detail::lineIntegralENOTangents(q, rising, order);
        ::emit("tangents." + std::to_string(order),
               Band(tangents.begin() + 1, tangents.end() - 1));
    }
    // The same rule on the band read backwards serves falling energies.
    const Values falling = sample({1.5, 1.1, .7, .3, .10005, .09, .02});
    const Band back(q.rbegin(), q.rend());
    auto tangents = detail::lineIntegralENOTangents(
        back, Values(falling.rbegin(), falling.rend()), 3);
    Band forward(tangents.rbegin() + 1, tangents.rend() - 1);
    for (auto &t: forward) t = -t;
    write("falling", q, falling);
    ::emit("falling.tangents", forward);

    // Constants the search sets before its first step.
    const Values near = sample({.1004, .35, .8, 1.3, .9, .4, .13});
    write("near", q, near);
    LineIntegralNEBOptions options;
    options.energy = energy;
    options.hbar = planck;
    options.jctcCompatible = true;
    options.maximumIterations = 0;
    LineIntegralFIREState constants;
    optimizeLineIntegralNEB(
        q, [&](const Band &) { return near; }, options, {}, &constants);
    ::emit("near.time_step", options.timeStep);
    ::emit("near.spring", constants.spring);
    ::emit("near.first", constants.contourLeft);
    ::emit("near.last", constants.contourRight);
}

void spacing()
{
    const Band uneven = curve(7);
    ::emit("uneven.path", uneven);
    ::emit("uneven.needs",
           double(lineIntegralStringNeedsReparameterization(uneven)));
    ::emit("uneven.redistributed", reparameterizeLineIntegralString(uneven));
}

PotentialEvaluation bowl(const V &q)
{
    const V stiffness = (V(3) << 1., 2., 3.).finished();
    return {.5 * q.dot(stiffness.cwiseProduct(q)), stiffness.cwiseProduct(q)};
}
void restoration()
{
    const Band source{(V(3) << -1.5, .1, .2).finished(),
                      (V(3) << -.9, .3, .1).finished(),
                      (V(3) << -.2, .7, .2).finished(),
                      (V(3) << .4, .5, .4).finished(),
                      (V(3) << 1.4, .1, .1).finished()};
    // The first interior needs several short steps, the second one step and
    // the third none.
    const Band trial{source[0], (V(3) << -.2, .1, .05).finished(),
                     (V(3) << -.2, .35, .1).finished(), source[3], source[4]};
    const auto native = [](const Band &points) {
        Values out;
        for (const auto &p: points) out.push_back(bowl(p));
        return out;
    };
    const auto sourceValues = native(source);
    write("source", source, sourceValues);
    ::emit("trial.path", trial);
    for (const double cap: {.15, .04}) {
        LineIntegralNEBOptions options;
        options.energy = .2;
        options.maximumStep = cap;
        Band path = trial;
        Values values = native(path);
        const auto result = restoreLineIntegralInterior(
            path, values, sourceValues, options, native);
        const std::string key = cap > .1 ? "restored" : "unrestored";
        write(key, path, values);
        ::emit(key + ".feasible", double(result.feasible));
        ::emit(key + ".batches", double(result.batchEvaluations));
        ::emit(key + ".points", double(result.pointEvaluations));
    }
}

// V = sech(x)^2 + 2 (y - .3 x^2)^2: the valley floor bends.
PotentialEvaluation bent(const V &q)
{
    const double s = 1. / std::cosh(q[0]), off = q[1] - .3 * q[0] * q[0];
    return {s * s + 2. * off * off,
            (V(2) << -2. * s * s * std::tanh(q[0]) - 2.4 * q[0] * off, 4. * off)
                .finished()};
}
void stationary()
{
    const auto native = [](const Band &points) {
        Values out;
        for (const auto &p: points) out.push_back(bent(p));
        return out;
    };
    Band seed;
    for (int j = 0; j < 9; ++j)
        seed.push_back((V(2) << -1. + .25 * j, .05 * j).finished());
    ::emit("seed.path", seed);
    LineIntegralNEBOptions options;
    options.energy = .3;
    options.spring = 1.5;
    options.contour = 4.;
    options.contourRight = 6.;
    options.forceTolerance = 1e-11;
    options.energyTolerance = 1e-11;
    options.maximumIterations = 200000;
    for (const auto action: {LineIntegralAction::MomentumTrapezoid,
                             LineIntegralAction::LinearPotential}) {
        const std::string key =
            action == LineIntegralAction::MomentumTrapezoid ? "trapezoid"
                                                            : "linear";
        options.action = action;
        const auto band = optimizeLineIntegralNEB(seed, native, options);
        const auto string = optimizeLineIntegralString(seed, native, options);
        ::emit("stationary.nudged." + key + ".converged",
               double(band.converged));
        ::emit("stationary.nudged." + key + ".path", band.path);
        ::emit("stationary.nudged." + key + ".action",
               band.state.abbreviatedAction);
        ::emit("stationary.string." + key + ".converged",
               double(string.converged));
        ::emit("stationary.string." + key + ".path", string.path);
        ::emit("stationary.string." + key + ".action",
               string.state.abbreviatedAction);
        if (action == LineIntegralAction::LinearPotential) {
            const auto orbit =
                lineIntegralOrbit(band, options.energy, 10, planck, .9);
            write("orbit", band.path, band.native);
            ::emit("orbit.action", orbit.abbreviatedAction);
            ::emit("orbit.period", orbit.period);
            ::emit("orbit.temperature", orbit.temperature);
            ::emit("orbit.euclidean_action", orbit.euclideanAction);
            ::emit("orbit.ring", orbit.ring);
        }
    }
}
}  // namespace

int main()
{
    ::emit("energy", energy);
    ::emit("planck", planck);
    forces();
    smoothed();
    spacing();
    restoration();
    stationary();
}
