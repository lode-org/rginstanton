// Closed paths on equal time steps: the Newton equations on constraint planes,
// actions, searches and the amplitude of a small orbit.
#include <Eigen/Eigenvalues>
#include <Eigen/QR>
#include <cmath>
#include <numbers>
#include <optional>

#include "emit.hpp"
#include "gpr/quantum/AmplitudeContinuation.h"
#include "gpr/quantum/NativeGPPath.h"
#include "gpr/quantum/ReflectedPotentialPath.h"
#include "gpr/quantum/TwistedConstraintNewton.h"
#include "process.hpp"

using namespace gpr::quantum;
using M = Eigen::MatrixXd;
using V = Eigen::VectorXd;

namespace {
V point(double x, double y)
{
    return (V(2) << x, y).finished();
}
M matrix(double xx, double xy, double yy)
{
    return (M(2, 2) << xx, xy, xy, yy).finished();
}
M rotation(double angle)
{
    return (M(2, 2) << std::cos(angle), -std::sin(angle), std::sin(angle),
            std::cos(angle))
        .finished();
}

// Wells of depth 1 at x = -1 and x = 1, a stiff mode y that follows x / 4 and
// a third coordinate without forces: V = x^4 - 2 x^2 + 2 (y - x / 4)^2.
PotentialEvaluation value(const V &p)
{
    const double x = p[0];
    double energy = x * x * (x * x - 2);
    V gradient = V::Zero(p.size());
    gradient[0] = 4 * x * (x * x - 1);
    if (p.size() > 1) {
        const double y = p[1] - .25 * x;
        energy += 2 * y * y;
        gradient[0] -= y;
        gradient[1] = 4 * y;
    }
    return {energy, gradient};
}
M curvature(const V &p)
{
    M out = M::Zero(p.size(), p.size());
    out(0, 0) = 12 * p[0] * p[0] - 4;
    if (p.size() > 1) {
        out(0, 0) += .25;
        out(0, 1) = out(1, 0) = -1;
        out(1, 1) = 4;
    }
    return out;
}
// With `fixed` the steps know only the curvature of the saddle point.
PathPotential callbacks(Eigen::Index d, bool fixed)
{
    PathPotential out;
    out.evaluate = value;
    if (fixed)
        out.searchHessian = [d](const V &) { return curvature(V::Zero(d)); };
    else
        out.hessian = curvature;
    return out;
}
MassMetric unit(Eigen::Index d)
{
    return MassMetric(V::Ones(d), V::Zero(d));
}
AffinePathBoundary periodic(Eigen::Index d, double sign = 1)
{
    return {sign * M::Identity(d, d), V::Zero(d)};
}

M stacked(const std::vector<M> &blocks)
{
    const Eigen::Index d = blocks.front().rows();
    M out(d * static_cast<Eigen::Index>(blocks.size()), blocks.front().cols());
    for (std::size_t j = 0; j < blocks.size(); ++j)
        out.middleRows(static_cast<Eigen::Index>(j) * d, d) = blocks[j];
    return out;
}
void emit(const std::string &key, const PathConstraints &planes)
{
    ::emit(key + ".normals", stacked(planes.normals));
    ::emit(key + ".target", M(planes.target));
}
std::vector<V> half(const std::vector<V> &ring)
{
    return {ring.begin(), ring.begin() + ring.size() / 2};
}

// A twisted chain of three coordinates per node with any curvatures, or one
// without a potential, which moves freely along the axis of its twist.
void constraints()
{
    M twist = M::Identity(3, 3);
    twist.topLeftCorner(2, 2) = rotation(.53);
    const M coupling = (M(3, 3) << 2., .3, -.1, .3, 1.5, .2, -.1, .2, 1.1)
                           .finished();
    ::emit("constraints.twist", twist);
    ::emit("constraints.coupling", coupling);
    const auto solve = [&](const std::string &key, std::size_t n,
                           Eigen::Index k, bool free) {
        const double scalar = 2.3;
        std::vector<M> diagonal;
        std::vector<V> gradient;
        const auto total = static_cast<Eigen::Index>(3 * n);
        M raw(total, k);
        for (std::size_t j = 0; j < n; ++j) {
            const double t = double(j);
            M own = 2 * (free ? M(scalar * M::Identity(3, 3)) : coupling);
            V slope(3);
            for (Eigen::Index a = 0; a < 3; ++a) {
                slope[a] = std::sin(1.3 * t + .7 * double(a) + .4);
                if (!free)
                    for (Eigen::Index b = 0; b < 3; ++b)
                        own(a, b) += .6 * std::cos(t + double(a + b));
                const auto row = static_cast<Eigen::Index>(3 * j) + a;
                raw(row, 0) = a == 2;
                for (Eigen::Index c = 1; c < k; ++c)
                    raw(row, c) = std::cos(.9 * double(row * c) + .3);
            }
            diagonal.push_back(own);
            gradient.push_back(slope);
        }
        const M normals = Eigen::HouseholderQR<M>(raw).householderQ() *
                          M::Identity(total, k);
        std::vector<M> blocks;
        for (std::size_t j = 0; j < n; ++j)
            blocks.push_back(
                normals.middleRows(static_cast<Eigen::Index>(3 * j), 3));
        const V correction = V::LinSpaced(k, .1, -.2);
        const auto step =
            free ? solveTwistedConstraints(diagonal, gradient, blocks, scalar,
                                           twist, correction)
                 : solveTwistedConstraints(diagonal, gradient, blocks, coupling,
                                           twist, correction);
        ::emit(key + ".diagonal", stacked(diagonal));
        ::emit(key + ".gradient", gradient);
        ::emit(key + ".normals", normals);
        ::emit(key + ".correction", M(correction));
        ::emit(key + ".displacement", step.displacement);
        ::emit(key + ".multipliers", M(step.multipliers));
    };
    solve("constraints.one", 1, 2, false);
    solve("constraints.two", 2, 2, false);
    solve("constraints.six", 6, 3, false);
    solve("constraints.free", 6, 2, true);
}

// Any path of particles with masses that ends on an image of its start.
void actions()
{
    const V masses = point(2., 5.), origin = point(.4, -.7);
    const MassMetric metric(masses, origin);
    const M linear = metric.roots().cwiseInverse().asDiagonal() * rotation(.6) *
                     metric.roots().asDiagonal();
    const V translation = point(.1, -.2);
    const auto boundary = physicalPathBoundary(metric, linear, translation);
    const std::vector<V> path{point(.3, -.2), point(.5, .1), point(-.4, .6)};
    ::emit("action.masses", M(masses));
    ::emit("action.origin", M(origin));
    ::emit("action.linear", linear);
    ::emit("action.translation", M(translation));
    ::emit("action.twist", boundary.twist);
    ::emit("action.offset", M(boundary.offset));
    ::emit("action.path", path);
    PotentialPathOptions options;
    options.duration = 1.7;
    options.energyShift = -.3;
    options.maximumIterations = 0;
    options.retainQuadratic = true;
    ::emit("action.duration", options.duration);
    ::emit("action.energy_shift", options.energyShift);
    const auto run = [&](const std::string &key) {
        const auto found = optimizePotentialPath(
            path, metric, callbacks(2, false), boundary, {}, options);
        ::emit(key + ".action", found.action);
        ::emit(key + ".gradient", found.fullGradient);
        auto energies = found.energies;
        energies.push_back(found.endpointEnergy);
        ::emit(key + ".energies", energies);
        for (std::size_t j = 0; j < found.fluctuationSegments.size(); ++j) {
            const auto &link = found.fluctuationSegments[j];
            const std::string at = key + ".link." + std::to_string(j);
            ::emit(at + ".a", link.A);
            ::emit(at + ".right_a", link.rightEndpoint());
            ::emit(at + ".l", link.L);
            ::emit(at + ".log_det_l", link.logDetL);
        }
    };
    run("action.free");
    options.harmonicReferenceHessian = matrix(1.2, .3, .8);
    ::emit("action.stable.curvature", options.harmonicReferenceHessian);
    run("action.stable");
    options.harmonicReferenceHessian = matrix(-1.4, .5, 2.1);
    options.referenceDiscretization =
        ReferenceDiscretization::FrequencyFittedKinetic;
    ::emit("action.fitted.curvature", options.harmonicReferenceHessian);
    run("action.fitted");
}

// The path from one well to the other on a ring that closes on its mirror
// image. The plane keeps its centre between two nodes.
void kink()
{
    const std::size_t n = 24;
    PotentialPathOptions options;
    options.duration = 8;
    options.energyShift = -1;
    options.forceTolerance = 1e-11;
    options.maximumStep = .3;
    std::vector<V> start;
    PathConstraints planes;
    double square = 0;
    for (std::size_t j = 0; j < n; ++j) {
        const double time =
            (double(j) - .5 * double(n - 1)) * options.duration / double(n);
        const double x = std::tanh(std::numbers::sqrt2 * time);
        start.push_back(point(x, .25 * x));
        planes.normals.push_back((1 - x * x) * point(1, .25));
        square += planes.normals.back().squaredNorm();
    }
    planes.target = V::Zero(1);
    for (std::size_t j = 0; j < n; ++j) {
        planes.normals[j] /= std::sqrt(square);
        planes.target += planes.normals[j].transpose() * start[j];
    }
    const auto found =
        optimizePotentialPath(start, unit(2), callbacks(2, false),
                              periodic(2, -1), planes, options);
    ::emit("kink.duration", options.duration);
    ::emit("kink.start", start);
    emit("kink", planes);
    ::emit("kink.path", found.path);
    ::emit("kink.action", found.action);
    ::emit("kink.force", found.fullForce);
}

// The path between the wells for particles with masses, from the forces of the
// valley and the curvature of a process that learns them.
void learned()
{
    const std::size_t n = 24;
    const MassMetric metric(point(1.3, .6), V::Zero(2));
    Process process{3., 1.2, 1e-12};
    ::emit("process.controls",
           std::vector<double>{process.amplitude, process.length,
                               process.noise});
    ::emit("learned.masses", M(metric.roots().cwiseAbs2()));
    PotentialPathOptions options;
    options.duration = 8;
    options.energyShift = -1;
    options.forceTolerance = 1e-11;
    options.maximumStep = .3;
    std::vector<V> start;
    PathConstraints planes;
    double square = 0;
    for (std::size_t j = 0; j < n; ++j) {
        const double time =
            (double(j) - .5 * double(n - 1)) * options.duration / double(n);
        const double x = std::tanh(1.2 * time);
        start.push_back(metric.weighted(point(x, .25 * x)));
        planes.normals.push_back((1 - x * x) *
                                 metric.weighted(point(1, .25)));
        square += planes.normals.back().squaredNorm();
    }
    planes.target = V::Zero(1);
    for (std::size_t j = 0; j < n; ++j) {
        planes.normals[j] /= std::sqrt(square);
        planes.target += planes.normals[j].transpose() * start[j];
    }
    NativeGPPath<Process> owner(process, metric, callbacks(2, false));
    const auto found = optimizePotentialPath(start, metric, owner.potential(),
                                             periodic(2, -1), planes, options);
    ::emit("learned.duration", options.duration);
    ::emit("learned.start", start);
    emit("learned", planes);
    ::emit("learned.path", found.path);
    ::emit("learned.action", found.action);
    ::emit("learned.force", found.fullForce);
    ::emit("learned.counts",
           std::vector<double>{double(found.evaluations),
                               double(owner.searchHessians()),
                               double(owner.fits())});
}

// A process that knows six points, calibrated at the saddle point.
void calibrated()
{
    const MassMetric metric(point(1.3, .6), point(.2, -.1));
    Process process{3., 1.2, 1e-8};
    NativeGPPath<Process> owner(process, metric, callbacks(2, false));
    const V saddle = V::Zero(2);
    owner.calibrateSearchCurvature(saddle, curvature(saddle));
    const auto surrogate = owner.taylorSurrogatePotential(value(saddle));
    const std::vector<V> known{point(-1., -.2), point(-.6, 0.),
                               point(-.3, .3), point(.4, -.2),
                               point(.8, .3), point(1.1, .1)};
    const std::vector<V> asked{saddle, point(.1, .05), point(-.7, .1),
                               point(.5, .6)};
    ::emit("calibrated.origin", M(metric.origin()));
    ::emit("calibrated.noise", process.noise);
    ::emit("calibrated.known", known);
    ::emit("calibrated.asked", asked);
    owner.potential().evaluateBatch(known);
    std::vector<double> energies;
    std::vector<V> gradients;
    std::vector<M> hessians;
    for (const auto &found: surrogate.evaluateBatch(asked)) {
        energies.push_back(found.energy);
        gradients.push_back(found.gradient);
    }
    for (const auto &x: asked) hessians.push_back(surrogate.searchHessian(x));
    ::emit("calibrated.energies", energies);
    ::emit("calibrated.gradients", gradients);
    ::emit("calibrated.hessians", stacked(hessians));
}

// Half of the orbit in the barrier, with the third coordinate held in the mean.
void reflected()
{
    PotentialPathOptions options;
    options.duration = 3.3;
    options.maximumStep = .2;
    options.forceTolerance = 1e-11;
    ::emit("reflected.duration", options.duration);
    const auto run = [&](const std::string &key, std::size_t nodes,
                         Eigen::Index d, bool fixed) {
        std::vector<V> start;
        PathConstraints planes;
        const Eigen::Index k = d == 3 ? 1 : 0;
        planes.target = V::Constant(k, .4);
        for (std::size_t j = 0; j < nodes; ++j) {
            const double angle =
                std::numbers::pi * (double(j) + .5) / double(nodes);
            V q = V::Zero(d);
            q[0] = .5 * std::cos(angle);
            if (d == 3) q[2] = .1 * std::sin(double(j));
            start.push_back(q);
            M normal = M::Zero(d, k);
            if (d == 3) normal(2, 0) = 1 / std::sqrt(double(nodes));
            planes.normals.push_back(normal);
        }
        options.nativeJacobianRefinement = fixed;
        const auto found = optimizeReflectedPotentialPath(
            start, unit(d), callbacks(d, fixed), planes, options);
        ::emit(key + ".start", start);
        if (k > 0) emit(key, planes);
        ::emit(key + ".path", half(found.path));
        ::emit(key + ".action", found.action);
        ::emit(key + ".force", found.fullForce);
    };
    run("reflected.eight", 8, 1, false);
    run("reflected.sixteen", 16, 1, false);
    run("reflected.held", 8, 3, false);
    run("reflected.refined", 8, 3, true);

    // Any half path of particles with masses.
    const V masses = point(2., 7.), origin = point(1.125, -2.25);
    const MassMetric metric(masses, origin);
    const std::vector<V> path{point(.3, -.7), point(-.4, .2), point(.9, .8)};
    std::vector<PotentialEvaluation> values;
    for (const auto &q: path) values.push_back(value(metric.physical(q)));
    PathConstraints none;
    none.target = V(0);
    none.normals.assign(path.size(), M(2, 0));
    options = {};
    options.duration = 4.25;
    options.energyShift = .375;
    const auto found =
        assessReflectedPotentialPath(path, metric, values, none, options);
    ::emit("assessed.masses", M(masses));
    ::emit("assessed.origin", M(origin));
    ::emit("assessed.duration", options.duration);
    ::emit("assessed.energy_shift", options.energyShift);
    ::emit("assessed.path", path);
    ::emit("assessed.action", found.action);
    ::emit("assessed.gradient", half(found.fullGradient));
}

// The path that swings along `direction` on n nodes, with the normals of its
// phase and of its amplitude.
struct Swing {
    std::vector<V> start;
    PathConstraints planes;
};
Swing swing(std::size_t n, const V &direction, double amplitude, double phase)
{
    const V along = direction.normalized() / std::sqrt(.5 * double(n));
    Swing out;
    out.planes.target = V::Zero(2);
    for (std::size_t j = 0; j < n; ++j) {
        const double angle = 2 * std::numbers::pi * double(j) / double(n);
        M normal(direction.size(), 2);
        normal << std::sin(angle - phase) * along,
            std::cos(angle - phase) * along;
        out.start.push_back(amplitude * std::cos(angle - phase) * direction);
        out.planes.target += normal.transpose() * out.start.back();
        out.planes.normals.push_back(normal);
    }
    return out;
}

void amplitudes()
{
    AmplitudeContinuationOptions options;
    options.path.duration = 3.3;
    options.path.maximumIterations = 200;
    options.path.maximumStep = .15;
    options.path.forceTolerance = 1e-11;
    ::emit("amplitude.duration", options.path.duration);
    const auto run = [&](const std::string &key, const Swing &swing,
                         std::optional<Eigen::Index> phase) {
        const Eigen::Index d = swing.start.front().size();
        const auto found =
            phase ? continuePotentialPathAmplitudeInPhasePlane(
                        swing.start, unit(d), callbacks(d, true), periodic(d),
                        swing.planes, *phase, options)
                  : continuePotentialPathAmplitude(
                        swing.start, unit(d), callbacks(d, true), periodic(d),
                        swing.planes, options);
        std::vector<double> coordinates, forces;
        for (const auto &sample: found.samples) {
            coordinates.push_back(sample.coordinate);
            forces.push_back(sample.forceOverCoordinate.value());
        }
        ::emit(key + ".start", swing.start);
        emit(key, swing.planes);
        ::emit(key + ".amplitudes", coordinates);
        ::emit(key + ".force_ratios", forces);
        ::emit(key + ".path", found.solution().path);
        ::emit(key + ".action", found.solution().action);
        ::emit(key + ".force", found.solution().fullForce);
        ::emit(key + ".converged",
               double(phase ? found.phasePlaneStationarityQualified
                            : found.converged));
    };
    const V one = V::Ones(1);
    run("amplitude.line.8", swing(8, one, .15, 0), {});
    run("amplitude.line.24", swing(24, one, .15, 0), {});
    run("amplitude.phase", swing(4, one, .15, .19), 0);
    const Eigen::SelfAdjointEigenSolver<M> saddle(curvature(V::Zero(2)));
    options.path.harmonicReferenceHessian =
        saddle.eigenvalues()[1] * saddle.eigenvectors().col(1) *
        saddle.eigenvectors().col(1).transpose();
    ::emit("amplitude.reference", options.path.harmonicReferenceHessian);
    run("amplitude.plane.8", swing(8, point(1, .25), .15, 0), {});
    run("amplitude.plane.24", swing(24, point(1, .25), .15, 0), {});
}
}  // namespace

int main()
{
    constraints();
    actions();
    kink();
    learned();
    calibrated();
    reflected();
    amplitudes();
}
