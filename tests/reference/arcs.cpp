// Arcs closed by one harmonic link: actions, Newton steps, path searches and
// the determinant relative to the harmonic loop.
#include <cmath>

#include "emit.hpp"
#include "gpr/quantum/FixedTimeArc.h"
#include "gpr/quantum/GPArcTailOptimizer.h"
#include "gpr/quantum/HarmonicPathCorrection.h"
#include "gpr/quantum/HarmonicTurningTail.h"
#include "gpr/quantum/JacobiAction.h"
#include "gpr/quantum/PositiveArcAction.h"
#include "process.hpp"

using namespace gpr::quantum;
using M = Eigen::MatrixXd;
using V = Eigen::VectorXd;

namespace {
const double hbar = .06465415129579072;

V point(double x, double y)
{
    return (V(2) << x, y).finished();
}
M matrix(double xx, double xy, double yy)
{
    return (M(2, 2) << xx, xy, xy, yy).finished();
}
M well(Eigen::Index d)
{
    return d == 1 ? M(M::Ones(1, 1)) : matrix(1., .2, 4.);
}

// A cubic decay channel x, alone or with a stiff mode y coupled to it:
// V = p.W.p/2 - x^3/2 + x^2 y^2/100.
PotentialEvaluation value(const V &p)
{
    const double x = p[0];
    if (p.size() == 1)
        return {.5 * x * x * (1 - x), V::Constant(1, x - 1.5 * x * x)};
    const double y = p[1];
    const V linear = well(2) * p;
    return {.5 * p.dot(linear) - .5 * x * x * x + .01 * x * x * y * y,
            V(linear + point(-1.5 * x * x + .02 * x * y * y, .02 * x * x * y))};
}
M curvature(const V &p)
{
    const double x = p[0];
    if (p.size() == 1) return M::Constant(1, 1, 1 - 3 * x);
    const double y = p[1];
    return well(2) +
           matrix(-3 * x + .02 * y * y, .04 * x * y, .02 * x * x);
}
M third(const V &p, const V &r)
{
    const double x = p[0], y = p[1];
    return r[0] * matrix(-3, .04 * y, .04 * x) +
           r[1] * matrix(.04 * y, .04 * x, 0);
}
ArcTailPotential callbacks(bool hessianActions)
{
    ArcTailPotential out;
    out.evaluate = [](const std::vector<V> &q) {
        std::vector<PotentialEvaluation> values;
        for (const auto &p: q) values.push_back(value(p));
        return values;
    };
    out.searchHessians = [](const std::vector<V> &q) {
        std::vector<M> values;
        for (const auto &p: q) values.push_back(curvature(p));
        return values;
    };
    if (hessianActions)
        out.physicalHessianActions = [](const std::vector<V> &q,
                                        const std::vector<V> &v) {
            std::vector<V> values;
            for (std::size_t j = 0; j < q.size(); ++j)
                values.push_back(curvature(q[j]) * v[j]);
            return values;
        };
    return out;
}

M row(std::initializer_list<double> values)
{
    M out(1, static_cast<Eigen::Index>(values.size()));
    Eigen::Index j = 0;
    for (const double x: values) out(0, j++) = x;
    return out;
}
void emit(const std::string &key, const ArcTailEvaluation &value)
{
    ::emit(key + ".action", value.action);
    ::emit(key + ".duration_gradient", value.durationGradient);
    ::emit(key + ".duration_hessian", value.durationHessian);
    ::emit(key + ".log_normalization", value.logKernelNormalization);
    ::emit(key + ".gradient", value.gradient);
    ::emit(key + ".duration_cross_gradient", value.durationCrossGradient);
    for (std::size_t j = 0; j < value.fluctuationSegments.size(); ++j) {
        const auto &link = value.fluctuationSegments[j];
        const std::string at = key + ".link." + std::to_string(j);
        ::emit(at + ".a", link.A);
        ::emit(at + ".right_a", link.rightEndpoint());
        ::emit(at + ".l", link.L);
    }
}
void emit(const std::string &key, const ArcTailNewtonStep &step)
{
    ::emit(key + ".displacement", step.displacement);
    ::emit(key + ".multipliers", M(step.multipliers));
    ::emit(key + ".duration", step.durationDisplacement);
    ::emit(key + ".schur", step.durationSchurComplement);
}
void emit(const std::string &key, const ArcTailForceGradientData &data)
{
    ::emit(key + ".residual_gradients", data.residualGradients);
    ::emit(key + ".residual_responses", data.residualResponses);
    ::emit(key + ".requests", double(data.physicalHessianActionRequests));
}
// Counts are points, batches, search Hessians, Hessian actions and steps.
void emit(const std::string &key, const ArcTailSearchResult &result)
{
    ::emit(key + ".path", result.path);
    ::emit(key + ".duration", result.arcDuration);
    ::emit(key + ".action", result.evaluation.action);
    ::emit(key + ".log_normalization",
           result.evaluation.logKernelNormalization);
    ::emit(key + ".residuals",
           row({result.fullForce, result.conditionalForce,
                result.energyResidual, result.constraintResidual}));
    ::emit(key + ".counts",
           row({double(result.evaluations), double(result.batchEvaluations),
                double(result.searchHessianEvaluations),
                double(result.physicalHessianActionEvaluations),
                double(result.acceptedSteps)}));
    ::emit(key + ".converged", double(result.converged));
}

void evaluations()
{
    const std::vector<double> shares{.1, .3, .4, .2};
    const double period = 6., duration = 1.7;
    const std::vector<V> path{point(.1, .02), point(.5, -.1), point(1.1, .2),
                              point(.7, .1), point(.2, -.05)};
    const auto potential = callbacks(true);
    const auto native = potential.evaluate(path);
    const auto hessians = potential.searchHessians(path);
    ::emit("arc.shares", shares);
    ::emit("arc.period", period);
    ::emit("arc.duration", duration);
    ::emit("arc.path", path);
    std::vector<M> normals(path.size(), M::Zero(2, 2));
    normals.front()(0, 0) = normals.back()(0, 1) = 1.;
    const V correction = point(.01, -.02);
    std::vector<V> displacement;
    for (std::size_t j = 0; j < path.size(); ++j)
        displacement.push_back(
            point(.01 * std::sin(double(j + 1)), .02 * std::cos(double(j))));
    ::emit("arc.correction", M(correction));
    ::emit("arc.displacement", displacement);
    for (const bool positive: {false, true}) {
        const std::string name = positive ? "arc.positive" : "arc.residual";
        const PositiveArcAction action(well(2), period, hbar, shares, positive);
        const auto state = action.evaluate(path, native, duration, hessians);
        emit(name, state);
        emit(name + ".newton", solveArcTailNewton(state, normals, correction));
        emit(name + ".fixed_newton",
             solveFixedTimeArcNewton(state, normals, correction));
        ::emit(name + ".quadratic_change",
               quadraticArcActionChange(state, displacement));
        const auto green = action.referenceModalGreen(duration);
        for (std::size_t k = 0; k < green.size(); ++k)
            ::emit(name + ".green." + std::to_string(k), green[k]);
    }
    const ArcTailAction action(well(2), period, hbar, shares);
    const auto evaluate = potential.evaluate;
    const ArcTailSearchOptions options;
    const auto exact = prepareArcTailForceGradient(
        action, path, duration, native, potential, options, evaluate);
    emit("arc.force_gradient.exact", exact);
    emit("arc.force_gradient.differences",
         prepareArcTailForceGradient(action, path, duration, native,
                                     callbacks(false), options, evaluate));
    std::vector<M> contractions;
    for (std::size_t j = 0; j < path.size(); ++j)
        contractions.push_back(third(path[j], exact.residualGradients[j]));
    emit("arc.force_gradient.value",
         evaluateArcTailForceGradient(action, path, native, duration, exact,
                                      hessians, contractions));
    const auto quadratic =
        referenceForceGradientQuadratic(curvature(path[2]), well(2), .4);
    ::emit("arc.force_gradient.quadratic.a", quadratic.A);
    ::emit("arc.force_gradient.quadratic.l", quadratic.L);
}

void indexOne()
{
    const M one = M::Identity(2, 2);
    M normal = M::Zero(6, 1);
    normal(5, 0) = 1;
    ::emit("index_one.normal", normal);
    for (const bool stable: {false, true}) {
        std::vector<gaussian::Segment> links(3);
        for (auto &link: links) {
            link.A = one;
            link.L = .01 * one;
            link.duration = 1.;
        }
        links[0].A = matrix(-2, 0, -.7);
        links[1].A = matrix(1, 0, 2);
        links[2].A = matrix(3, 0, 4);
        links[0].rightA = links[2].rightA = .4 * one;
        if (stable)
            for (auto &link: links) link.A += 4 * one;
        const std::string name =
            stable ? "index_one.stable" : "index_one.unstable";
        for (std::size_t j = 0; j < links.size(); ++j) {
            const std::string at = name + ".link." + std::to_string(j);
            ::emit(at + ".a", links[j].A);
            ::emit(at + ".right_a", links[j].rightEndpoint());
            ::emit(at + ".l", links[j].L);
        }
        const auto kernel = indexOneArcKernel(links, normal);
        ::emit(name + ".shift", kernel.shift);
        ::emit(name + ".factorizations", double(kernel.factorizations));
    }
}

struct Seed {
    std::vector<V> path;
    PathConstraints phase;
    M normal;
    std::vector<double> times;
};
// sech^2(t/2) solves the scalar problem; `width` stretches it in time.
Seed seed(std::size_t n, double duration, Eigen::Index d, double width)
{
    Seed out;
    const double step = duration / double(n - 1);
    out.normal = M::Zero(Eigen::Index(n) * d, 1);
    for (std::size_t j = 0; j < n; ++j) {
        const double t = step * double(j) - .5 * duration;
        const double q = 1 / std::pow(std::cosh(t / (2 * width)), 2);
        out.path.push_back(d == 1 ? V(V::Constant(1, q)) : point(q, -.05 * q));
        out.times.push_back(step * double(j));
        out.normal(Eigen::Index(j) * d, 0) = -q * std::tanh(t / 2);
    }
    // Opposite halves cancel to the last bit, so the constraint stays odd.
    for (std::size_t j = 0; j < n / 2; ++j) {
        const auto k = n - 1 - j;
        out.path[k] = out.path[j];
        out.normal(Eigen::Index(k) * d, 0) = -out.normal(Eigen::Index(j) * d, 0);
    }
    out.normal(Eigen::Index(n / 2) * d, 0) = 0;
    out.normal /= out.normal.norm();
    out.phase.target = V::Zero(1);
    for (std::size_t j = 0; j < n; ++j)
        out.phase.normals.push_back(
            out.normal.middleRows(Eigen::Index(j) * d, d));
    return out;
}

// The channel as its own model.
struct Itself {
    void addObservations(const std::vector<V> &,
                         const std::vector<PotentialEvaluation> &)
    {
    }
    void refit(const std::vector<V> &, const std::vector<PotentialEvaluation> &)
    {
    }
    std::vector<PotentialEvaluation> evaluate(const std::vector<V> &q) const
    {
        return callbacks(false).evaluate(q);
    }
};
// A search on a model of the channel. Counts are points, batches, fits and
// refused paths.
template <class Action, class Model>
void learn(const std::string &key, const Action &action,
           const std::vector<V> &start, double duration,
           const PathConstraints &planes, Model model,
           const GPArcTailOptions &options)
{
    const auto found = optimizeGPArcTail(action, start, duration, planes,
                                         callbacks(true), model, options);
    ::emit(key + ".path", found.native.path);
    ::emit(key + ".duration", found.native.arcDuration);
    ::emit(key + ".action", found.native.evaluation.action);
    ::emit(key + ".force", found.native.conditionalForce);
    ::emit(key + ".counts",
           row({double(found.nativeEvaluations), double(found.nativeBatches),
                double(found.refits), double(found.rejectedProposals)}));
    ::emit(key + ".converged", double(found.native.converged));
}

void freeDuration()
{
    const std::size_t n = 17;
    const double radius = .01, duration = 4 * std::acosh(std::sqrt(1 / radius)),
                 period = 150.;
    ::emit("free.period", period);
    ::emit("free.duration", duration);
    ::emit("free.radius", radius);
    ArcTailSearchOptions options;
    options.requireFullStationarity = false;
    options.forceTolerance = 2e-9;
    options.energyTolerance = 2e-11;
    options.maximumStep = .2;
    for (const Eigen::Index d: {1, 2}) {
        const auto start = seed(n, duration, d, 1.);
        PathConstraints cuts;
        cuts.normals.assign(n, M::Zero(d, 2));
        cuts.normals.front()(0, 0) = cuts.normals.back()(0, 1) = 1;
        cuts.target = V::Constant(2, radius);
        const std::string name = "free." + std::to_string(int(d));
        ::emit(name + ".seed", start.path);
        const ArcTailAction action(
            well(d), period, hbar,
            std::vector<double>(n - 1, 1. / double(n - 1)));
        emit(name, optimizeArcTail(action, start.path, duration, cuts,
                                   callbacks(d == 2), options));
        if (d == 1) continue;
        GPArcTailOptions learned;
        learned.native = options;
        learn(name + ".itself", action, start.path, duration, cuts, Itself{},
              learned);
    }
}

// The rate of one bounce. The momenta at the nodes are those of the links of
// the action, so the arc links of a primitive arc have one speed.
void bounce(const std::string &name, const PositiveArcAction &action,
            bool primitive, double planck, const ArcTailSearchResult &result,
            const Seed &start,
            const std::vector<HarmonicPointCurvature> &updates)
{
    const auto n = result.path.size();
    const HarmonicPathCorrection correction(
        V::Ones(1), action.period(), start.times, updates, start.normal, {},
        1e-12, action.referenceModalGreen(result.arcDuration));
    ::emit(name + ".log_ratio", correction.logAbsDeterminantRatio());
    ::emit(name + ".inertia", row({double(correction.inertia().positive),
                                   double(correction.inertia().negative),
                                   double(correction.inertia().unresolved)}));
    V velocity = V::Zero(Eigen::Index(n));
    for (std::size_t j = 0; j < n; ++j) {
        const auto next = (j + 1) % n;
        const double h =
            j + 1 == n ? action.period() - result.arcDuration
                       : result.arcDuration * action.arcWeights()[j];
        const auto link = gaussian::exactSegment(M::Ones(1, 1), h);
        const bool free = primitive && next != 0;
        const double a = free ? 1 / h : link.A(0, 0),
                     l = free ? 1 / h : link.L(0, 0), left = result.path[j][0],
                     right = result.path[next][0];
        velocity[Eigen::Index(j)] += .5 * (l * right - a * left);
        velocity[Eigen::Index(next)] += .5 * (a * right - l * left);
    }
    ::emit(name + ".velocity", M(velocity));
    const double rate =
        std::log(std::abs(start.normal.col(0).dot(velocity))) -
        .5 * std::log(2 * std::acos(-1.) * planck) -
        .5 * correction.logAbsDeterminantRatio() -
        result.evaluation.action / planck;
    ::emit(name + ".log_rate", rate);
}

void fixedTime()
{
    const std::size_t n = 33;
    const double period = 150., duration = 24., planck = .05;
    ::emit("fixed.period", period);
    ::emit("fixed.duration", duration);
    ::emit("fixed.hbar", planck);
    const std::vector<double> shares(n - 1, 1. / double(n - 1));
    for (const Eigen::Index d: {1, 2}) {
        const std::string name = "fixed." + std::to_string(int(d));
        const auto start = seed(n, duration, d, 1.),
                   broad = seed(n, duration, d, 2.);
        ::emit(name + ".seed", start.path);
        ::emit(name + ".broad_seed", broad.path);
        ::emit(name + ".normal", start.normal);
        auto options = fixedTimeArcOptions();
        options.forceTolerance = 1e-10;
        options.maximumStep = .1;
        const PositiveArcAction residual(well(d), period, planck, shares,
                                         false),
            positive(well(d), period, planck, shares, true);
        const auto potential = callbacks(true);
        const auto run = [&](const std::string &key, const auto &action,
                             const std::vector<V> &path,
                             const ArcTailSearchOptions &selected,
                             double radius) {
            auto result =
                optimizeFixedTimeArc(action, path, duration, start.phase,
                                     potential, selected, {}, radius);
            emit(name + key, result);
            return result;
        };
        const double unlimited = std::numeric_limits<double>::infinity();
        const auto plain =
            run(".residual", residual, start.path, options, unlimited);
        const auto primitive =
            run(".positive", positive, start.path, options, unlimited);
        run(".contracted", residual, broad.path, options, unlimited);
        run(".trust", residual, broad.path, options, .05);
        auto selected = options;
        selected.indexOneSearch = true;
        run(".index_one", residual, broad.path, selected, unlimited);
        selected = options;
        selected.reflectionEvenPath = true;
        run(".reflected", positive, start.path, selected, unlimited);
        selected = options;
        selected.referenceForceGradient = true;
        const auto corrected =
            run(".force_gradient", residual, start.path, selected, unlimited);
        if (d == 2) {
            GPArcTailOptions learned;
            learned.fixedTimeQuadrature = true;
            learned.native = options;
            learn(name + ".itself", residual, start.path, duration, start.phase,
                  Itself{}, learned);
            // The first of these two contracts the path on the model and then
            // refuses it, because the forces grow on the way.
            const Process process{3., 1.2, 1e-12};
            ::emit("process.controls",
                   std::vector<double>{process.amplitude, process.length,
                                       process.noise});
            learned.native.forceTolerance = 1e-6;
            learn(name + ".refused", residual, start.path, duration,
                  start.phase, process, learned);
            learned.native.indexOneSearch = true;
            learn(name + ".learned", residual, broad.path, duration,
                  start.phase, process, learned);
            continue;
        }
        const auto updates = [&](const ArcTailSearchResult &result,
                                 bool dressed) {
            const double step = duration / double(n - 1);
            std::vector<HarmonicPointCurvature> out;
            for (std::size_t j = 0; j < n; ++j) {
                const double weight = step * (j == 0 || j + 1 == n ? .5 : 1.),
                             q = result.path[j][0];
                out.push_back(
                    {j, V::Ones(1),
                     weight * (-3 * q + (dressed ? 9. / 8. : 0.) * step * step *
                                            q * q)});
            }
            return out;
        };
        bounce(name + ".residual", residual, false, planck, plain, start,
               updates(plain, false));
        bounce(name + ".positive", positive, true, planck, primitive, start,
               updates(primitive, false));
        bounce(name + ".force_gradient", residual, false, planck, corrected,
               start, updates(corrected, true));
    }
}

// Signed point curvatures on a two-mode loop, with and without constraints.
void pathCorrection()
{
    const V frequencies = point(.9, 2.1);
    const double period = 5.;
    const std::vector<double> times{.4, 1.3, 2.9, 4.1};
    const M modes = (M(2, 2) << .8, -.6, .6, .8).finished();
    std::vector<HarmonicPointCurvature> updates{
        {0, point(1., .2), .7},
        {1, point(.3, -1.), -.4},
        {1, point(.9, .1), 1.1},
        {3, point(.5, .5), .6}};
    M constraint(8, 1);
    for (Eigen::Index i = 0; i < 8; ++i) constraint(i, 0) = std::cos(double(i));
    constraint /= constraint.norm();
    ::emit("correction.frequencies", M(frequencies));
    ::emit("correction.period", period);
    ::emit("correction.times", times);
    ::emit("correction.modes", modes);
    ::emit("correction.normal", constraint);
    M listed(4, 4);
    for (Eigen::Index j = 0; j < 4; ++j) {
        const auto &u = updates[std::size_t(j)];
        listed.row(j) << double(u.node), u.direction[0], u.direction[1],
            u.strength;
    }
    ::emit("correction.updates", listed);
    for (const bool saddle: {false, true})
        for (const bool constrained: {false, true}) {
            auto selected = updates;
            if (saddle) selected[1].strength = -30.;
            const HarmonicPathCorrection result(
                frequencies, period, times, selected,
                constrained ? constraint : M(M(8, 0)), modes);
            const std::string name =
                std::string("correction.") + (saddle ? "saddle" : "stable") +
                (constrained ? ".constrained" : ".free");
            ::emit(name + ".strength", selected[1].strength);
            ::emit(name + ".log_ratio", result.logAbsDeterminantRatio());
            ::emit(name + ".inertia",
                   row({double(result.inertia().positive),
                        double(result.inertia().negative),
                        double(result.inertia().unresolved)}));
            for (const std::size_t node: {0, 2})
                ::emit(name + ".response." + std::to_string(node),
                       result.marginalResponse(node));
            if (result.inertia().negative == 1)
                ::emit(name + ".section", M(result.stableSectionNormal()));
            else if (!result.inertia().negative)
                ::emit(name + ".covariance",
                       result.marginalCovariance(2, hbar));
        }
}

void reflection()
{
    std::vector<V> path;
    for (int j = 0; j < 5; ++j)
        path.push_back(point(std::sin(double(j)), .1 * double(j * j)));
    ::emit("reflection.path", path);
    auto outgoing = path, averaged = path;
    ::emit("reflection.outgoing.correction", reflectOutgoingBand(outgoing));
    ::emit("reflection.outgoing.path", outgoing);
    ::emit("reflection.averaged.correction",
           projectReflectionEvenBand(averaged));
    ::emit("reflection.averaged.path", averaged);
}

// The first node lies on the energy contour, so its momentum vanishes.
void jacobi()
{
    const std::vector<V> path{point(.1, .02), point(.3, .05), point(.6, -.02),
                              point(.8, .1)};
    const auto native = callbacks(false).evaluate(path);
    const double energy = native.front().energy;
    const auto result = evaluateJacobiPath(path, native, energy);
    ::emit("jacobi.path", path);
    ::emit("jacobi.energy", energy);
    ::emit("jacobi.action", result.action);
    ::emit("jacobi.traversal_time", result.traversalTime);
    ::emit("jacobi.gradient", result.gradient);
}

void turningTail()
{
    const HarmonicTurningTail tail(well(2));
    const V q = point(.3, -.1);
    ::emit("tail.point", M(q));
    for (const double half: {.004, 1.3, 40.}) {
        const auto result = tail.evaluate(q, half, hbar);
        const std::string name = half < .1 ? "tail.short"
                                 : half < 10 ? "tail.middle"
                                             : "tail.long";
        ::emit(name + ".half_duration", half);
        ::emit(name + ".action", result.action);
        ::emit(name + ".abbreviated_action", result.abbreviatedAction);
        ::emit(name + ".log_energy", result.logEnergy);
        ::emit(name + ".log_energy_derivative", result.logEnergyDerivative);
        ::emit(name + ".log_diagonal_kernel", result.logDiagonalKernel);
        ::emit(name + ".momentum", M(result.momentum));
        ::emit(name + ".turning_point", M(result.turningPoint));
    }
    ::emit("tail.log_energy", -9.);
    ::emit("tail.half_duration", tail.halfDurationForLogEnergy(q, -9., hbar));
}
}  // namespace

int main()
{
    ::emit("hbar", hbar);
    evaluations();
    indexOne();
    freeDuration();
    fixedTime();
    pathCorrection();
    reflection();
    jacobi();
    turningTail();
    return 0;
}
