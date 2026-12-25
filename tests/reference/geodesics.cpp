// Reference values of the geodesic units. The text format is emit.hpp.
#include <Eigen/Geometry>
#include <cmath>
#include <vector>

#include "emit.hpp"
#include "gpr/quantum/GeodesicMeshProjection.h"
#include "gpr/quantum/GeodesicProposalTrust.h"
#include "gpr/quantum/SphereEnergyProjection.h"
#include "gpr/quantum/ThermalGeodesicSeed.h"
#include "gpr/quantum/ZeroEnergyGeodesic.h"

using gpr::quantum::PotentialEvaluation;
using M = Eigen::MatrixXd;
using V = Eigen::VectorXd;

namespace {
V point2(double x, double y)
{
    V q(2);
    q << x, y;
    return q;
}

M rotation2(double angle)
{
    M rotation(2, 2);
    rotation << std::cos(angle), -std::sin(angle), std::sin(angle),
        std::cos(angle);
    return rotation;
}

std::vector<PotentialEvaluation> cubic_values(const std::vector<V>& q,
                                              const M& rotation)
{
    std::vector<PotentialEvaluation> result;
    for (const auto& p : q) {
        const V x = rotation.transpose() * p;
        V g(2);
        g << x[0] - 1.5 * x[0] * x[0], 4 * x[1] + .3 * x[1] * x[1];
        result.push_back({.5 * x[0] * x[0] * (1 - x[0]) + 2 * x[1] * x[1] +
                              .1 * x[1] * x[1] * x[1],
                          V(rotation * g)});
    }
    return result;
}

std::vector<M> cubic_hessians(const std::vector<V>& q, const M& rotation)
{
    std::vector<M> result;
    for (const auto& p : q) {
        const V x = rotation.transpose() * p;
        M h = M::Zero(2, 2);
        h(0, 0) = 1 - 3 * x[0];
        h(1, 1) = 4 + .6 * x[1];
        result.push_back(rotation * h * rotation.transpose());
    }
    return result;
}
}  // namespace

int main()
{
    const double pi = std::acos(-1.);
    std::vector<V> seed;
    for (int j = 0; j < 7; ++j) {
        const double x = double(j) / 6;
        V q(3);
        q << x, .25 * std::sin(pi * x), .06 * std::sin(2 * pi * x);
        seed.push_back(q);
    }
    const std::vector<double> weights = {1., .8, 1.2, .9, 1.1, 1.};
    const auto projected =
        gpr::quantum::retractGeodesicMesh(seed, weights, 1e-13);
    emit("mesh.projected", projected);
    emit("mesh.constraint",
         gpr::quantum::geodesicMeshConstraints(projected, weights));
    auto weighted = weights;
    for (auto& w : weighted) w *= 1e120;
    emit("mesh.weight_scaled",
         gpr::quantum::retractGeodesicMesh(seed, weighted, 1e-13));
    auto halfway = seed;
    for (std::size_t j = 0; j < seed.size(); ++j)
        halfway[j] = .6 * projected[j] + .4 * seed[j];
    const V target = .4 * gpr::quantum::geodesicMeshConstraints(seed, weights);
    emit("mesh.continued",
         gpr::quantum::retractGeodesicMesh(halfway, weights, 1e-13, target));
    emit("mesh.target", target);

    const std::vector<V> chart = {point2(0., 0.), point2(.2, .1),
                                  point2(1., -.2), point2(1.4, .3)};
    emit("regrid.uniform", gpr::quantum::regridGeodesicPath(chart, {}));
    emit("regrid.graded",
         gpr::quantum::regridGeodesicPath(chart, {1., 3., 1.}));

    V center(3);
    center << .3, -.2, .1;
    V axis(3);
    axis << 1., 2., 3.;
    axis.normalize();
    M householder = M::Identity(3, 3) - 2 * axis * axis.transpose();
    V initial(3);
    initial << std::cos(.25), std::sin(.25), 0.;
    const V sphere_point = center + householder * initial;
    auto sphere_value = [&](const V& q) {
        const V x = householder.transpose() * (q - center);
        V g = V::Zero(3);
        g[0] = .2 * x[0];
        g[1] = 1.;
        return PotentialEvaluation{x[1] + .1 * x[0] * x[0] - .05,
                                   V(householder * g)};
    };
    const auto sphere = gpr::quantum::projectSphereEnergy(
        center, sphere_point, sphere_value(sphere_point), 0., 1e-12,
        sphere_value);
    emit("sphere.point", sphere.point);
    emit("sphere.energy", sphere.value.energy);
    emit("sphere.gradient", sphere.value.gradient);
    emit("sphere.evaluations", double(sphere.evaluations));
    emit("sphere.converged", sphere.converged ? 1. : 0.);

    const double angle = .37;
    const M rotation = rotation2(angle);
    M diagonal = M::Zero(2, 2);
    diagonal(0, 0) = 1;
    diagonal(1, 1) = 2;
    const M omega = rotation * diagonal * rotation.transpose();
    std::vector<V> q;
    for (int j = 0; j < 5; ++j) {
        V x(2);
        x << .01 + double(j) / 4, .001 + .01 * std::sin(pi * j / 4);
        q.push_back(rotation * x);
    }
    const auto evaluated = gpr::quantum::evaluateZeroEnergyGeodesic(
        omega, .01, q, cubic_values(q, rotation), 1.,
        cubic_hessians(q, rotation));
    emit("evaluate.path", q);
    emit("evaluate.omega", omega);
    for (std::size_t row = 0; row < q.size(); ++row) {
        emit("evaluate.residual." + std::to_string(row), evaluated.residual[row]);
        emit("evaluate.lower." + std::to_string(row), evaluated.lower[row]);
        emit("evaluate.diagonal." + std::to_string(row),
             evaluated.diagonal[row]);
        emit("evaluate.upper." + std::to_string(row), evaluated.upper[row]);
    }
    emit("evaluate.force", evaluated.forceResidual);
    emit("evaluate.momentum", evaluated.momentumResidual);
    emit("evaluate.radius", evaluated.radiusResidual);
    emit("evaluate.mesh", evaluated.meshResidual);
    emit("evaluate.turning_energy", evaluated.turningEnergyResidual);
    emit("evaluate.tail_out", evaluated.tailPointsOutward ? 1. : 0.);
    emit("evaluate.turning_in", evaluated.turningPointsInward ? 1. : 0.);
    const auto step = gpr::quantum::solveZeroEnergyGeodesicStep(evaluated);
    emit("evaluate.step", step);

    std::vector<V> graded_q;
    const double hm = .2, hp = .5, curve = .4;
    for (double t : {-hm, 0., hp}) graded_q.push_back(point2(2 + t, 1 + curve * t * t));
    V graded_gradient = point2(.3, 8 * curve);
    std::vector<PotentialEvaluation> graded_values;
    for (const auto& p : graded_q)
        graded_values.push_back(
            {2 + graded_gradient.dot(p - graded_q[1]), graded_gradient});
    const std::vector<M> graded_hessian(3, M::Zero(2, 2));
    const auto graded = gpr::quantum::evaluateZeroEnergyGeodesic(
        M::Identity(2, 2), .1, graded_q, graded_values, 1., graded_hessian,
        {hm, hp});
    emit("graded.residual", graded.residual);
    emit("graded.mesh", graded.meshResidual);
    for (std::size_t row = 0; row < graded_q.size(); ++row) {
        emit("graded.lower." + std::to_string(row), graded.lower[row]);
        emit("graded.diagonal." + std::to_string(row), graded.diagonal[row]);
        emit("graded.upper." + std::to_string(row), graded.upper[row]);
    }

    std::vector<V> opt_seed;
    for (int j = 0; j < 9; ++j) {
        const double s = double(j) / 8;
        V x(2);
        x << .01 + s, .0002 + .012 * std::sin(pi * s);
        opt_seed.push_back(rotation * x);
    }
    gpr::quantum::ZeroEnergyGeodesicPotential potential;
    potential.evaluate = [&](const auto& p) { return cubic_values(p, rotation); };
    potential.searchHessians = [&](const auto& p) {
        return cubic_hessians(p, rotation);
    };
    gpr::quantum::ZeroEnergyGeodesicOptions options;
    options.forceTolerance = 1e-8;
    options.momentumTolerance = 1e-10;
    options.radiusTolerance = 1e-11;
    options.meshTolerance = 1e-11;
    options.energyTolerance = 1e-11;
    const auto optimized = gpr::quantum::optimizeZeroEnergyGeodesic(
        omega, .01, opt_seed, potential, options);
    emit("optimize.path", optimized.path);
    emit("optimize.force", optimized.evaluation.forceResidual);
    emit("optimize.momentum", optimized.evaluation.momentumResidual);
    emit("optimize.radius", optimized.evaluation.radiusResidual);
    emit("optimize.mesh", optimized.evaluation.meshResidual);
    emit("optimize.turning_energy", optimized.evaluation.turningEnergyResidual);
    emit("optimize.evaluations", double(optimized.evaluations));
    emit("optimize.batches", double(optimized.batchEvaluations));
    emit("optimize.hessians", double(optimized.searchHessianEvaluations));
    emit("optimize.steps", double(optimized.acceptedSteps));
    emit("optimize.converged", optimized.converged ? 1. : 0.);

    const double hbar = .06465415129579072;
    const M well = M::Identity(1, 1);
    std::vector<V> arc{V::Constant(1, .1), V::Constant(1, .2),
                       V::Constant(1, .4)};
    std::vector<PotentialEvaluation> arc_values{
        {.005, V::Constant(1, .15)},
        {.02, V::Zero(1)},
        {-.01, V::Constant(1, -.15)}};
    for (double period : {20., 2000.}) {
        const auto matched = gpr::quantum::matchThermalJacobiPeriod(
            well, arc, arc_values, period, hbar);
        const std::string key = period == 20. ? "period.20" : "period.2000";
        emit(key + ".energy", matched.energy);
        emit(key + ".log_energy", matched.logEnergy);
        emit(key + ".tail", matched.tailHalfDuration);
        emit(key + ".arc_time", matched.oneWayArcTime);
        emit(key + ".period", matched.period);
        emit(key + ".residual", matched.periodResidual);
        emit(key + ".abbreviated", matched.abbreviatedAction);
        emit(key + ".canonical", matched.canonicalAction);
        emit(key + ".outer_energy", matched.outerContourEnergyError);
        emit(key + ".matching_energy", matched.matchingEnergyError);
        emit(key + ".momentum", matched.tailMomentum);
        emit(key + ".turning", matched.outerTurningPoint);
        emit(key + ".momentum_residual", matched.cutMomentumResidual);
        emit(key + ".turning_shift", matched.outerTurningDisplacement);
    }

    std::vector<V> bounce;
    std::vector<PotentialEvaluation> bounce_values;
    for (unsigned j = 0; j < 33; ++j) {
        const double x = .01 + .99 * j / 32.;
        V p = V::Zero(2), g = V::Zero(2);
        p[0] = x;
        g[0] = x - 1.5 * x * x;
        bounce.push_back(p);
        bounce_values.push_back({.5 * x * x * (1 - x), g});
    }
    M bounce_well = M::Identity(2, 2);
    bounce_well(1, 1) = 4.;
    const gpr::quantum::ThermalGeodesicSeed thermal(bounce_well, bounce, bounce_values,
                                                    150., hbar);
    emit("seed.log_energy", thermal.matching().logEnergy);
    emit("seed.energy", thermal.matching().energy);
    emit("seed.tail", thermal.matching().tailHalfDuration);
    emit("seed.arc_time", thermal.matching().oneWayArcTime);
    emit("seed.canonical", thermal.matching().canonicalAction);
    emit("seed.ring", thermal.ring(8));
    emit("seed.at_tail", thermal.at(thermal.matching().tailHalfDuration));
    emit("seed.at_half", thermal.at(75.));

    const double trust = .005;
    std::vector<V> trust_seed;
    for (int j = 0; j < 9; ++j) {
        const double t = j / 8.;
        trust_seed.push_back(
            point2(.01 + .99 * t, .01 * std::sin(pi * t)));
    }
    gpr::quantum::ZeroEnergyGeodesicPotential model;
    model.evaluate = [](const auto& points) {
        std::vector<PotentialEvaluation> result;
        for (const auto& node : points) {
            result.push_back({.5 * node[0] * node[0] * (1 - node[0]) +
                                  node[1] * node[1],
                              point2(node[0] - 1.5 * node[0] * node[0],
                                     2 * node[1])});
        }
        return result;
    };
    model.searchHessians = [](const auto& points) {
        std::vector<M> result;
        for (const auto& node : points) {
            M h = M::Zero(2, 2);
            h(0, 0) = 1 - 3 * node[0];
            h(1, 1) = 2;
            result.push_back(h);
        }
        return result;
    };
    auto bounded =
        gpr::quantum::restrictGeodesicProposal(model, trust_seed, trust);
    M trust_omega = M::Zero(2, 2);
    trust_omega(0, 0) = 1;
    trust_omega(1, 1) = std::sqrt(2.);
    gpr::quantum::ZeroEnergyGeodesicOptions trust_options;
    trust_options.maximumStep = .02;
    trust_options.forceTolerance = 1e-8;
    trust_options.maximumBacktracks = 24;
    const auto trusted = gpr::quantum::optimizeZeroEnergyGeodesic(
        trust_omega, .01, trust_seed, bounded, trust_options);
    emit("trust.path", trusted.path);
    emit("trust.force", trusted.evaluation.forceResidual);
    emit("trust.steps", double(trusted.acceptedSteps));
    emit("trust.evaluations", double(trusted.evaluations));
    emit("trust.converged", trusted.converged ? 1. : 0.);
    double farthest = 0.;
    for (std::size_t j = 0; j < trust_seed.size(); ++j)
        farthest = std::max(farthest, (trusted.path[j] - trust_seed[j]).norm());
    emit("trust.farthest", farthest);
    return 0;
}
