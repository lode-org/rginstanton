// Gaussian links, open and closed chains, constraints and bath references.
#include <Eigen/QR>
#include <cmath>

#include "emit.hpp"
#include "gpr/quantum/FrequencyFittedKinetic.h"
#include "gpr/quantum/GaussianSegments.h"
#include "gpr/quantum/GaussianTwistedRestriction.h"
#include "gpr/quantum/GaussianTwistedTrace.h"
#include "gpr/quantum/HarmonicReference.h"

using namespace gpr::quantum;
using M = Eigen::MatrixXd;
using V = Eigen::VectorXd;

namespace {
// A stiff, a middle and a soft mode; `softening` makes the last one unstable.
M hessian(int link, double softening)
{
    M h(3, 3);
    h << 2., .3, -.2, .3, 5., .4, -.2, .4, .9;
    const double s = .35 * link;
    h(0, 0) += s;
    h(1, 2) += .1 * s;
    h(2, 1) += .1 * s;
    h(2, 2) -= softening * (1 + .2 * link);
    return h;
}

void emit(const std::string &key, const gaussian::Segment &link)
{
    ::emit(key + ".a", link.A);
    ::emit(key + ".right_a", link.rightEndpoint());
    ::emit(key + ".l", link.L);
    ::emit(key + ".log_det_l", link.logDetL);
    ::emit(key + ".duration", link.duration);
}

void emit(const std::string &key, const gaussian::Inertia &inertia)
{
    ::emit(key + ".inertia",
           M((M(1, 3) << double(inertia.positive), double(inertia.negative),
              double(inertia.zero))
                 .finished()));
}

void chain(const std::string &key, double softening,
           const std::vector<double> &durations, double hbar)
{
    std::vector<gaussian::Segment> links;
    for (std::size_t j = 0; j < durations.size(); ++j) {
        const M h = hessian(int(j), softening);
        ::emit(key + ".hessian." + std::to_string(j), h);
        links.push_back(gaussian::exactSegment(h, durations[j]));
        emit(key + ".link." + std::to_string(j), links.back());
    }
    const gaussian::Factorization open(links);
    ::emit(key + ".open.log_abs_det_k", open.logAbsDetK());
    ::emit(key + ".open.log_abs_d", open.logAbsD());
    emit(key + ".open", open.inertia());
    const Eigen::Index interior = open.interiorDimension(),
                       d = open.blockDimension(), total = interior + d;
    M sources(interior, 3);
    for (Eigen::Index i = 0; i < interior; ++i)
        for (Eigen::Index j = 0; j < 3; ++j)
            sources(i, j) = std::sin(double(i + 1 + 3 * j));
    ::emit(key + ".open.sources", sources);
    ::emit(key + ".open.solution", open.solve(sources));
    const auto blocks = open.inverseDiagonalBlocks();
    for (std::size_t j = 0; j < blocks.size(); ++j)
        ::emit(key + ".open.inverse_block." + std::to_string(j), blocks[j]);
    V normal(interior);
    for (Eigen::Index i = 0; i < interior; ++i)
        normal[i] = std::cos(double(i));
    normal.normalize();
    const auto restricted = open.restrictUnitNormal(normal);
    ::emit(key + ".open.normal", normal);
    ::emit(key + ".open.restricted.log_abs_d", restricted.logAbsD);
    ::emit(key + ".open.restricted.sign", restricted.sign);
    ::emit(key + ".open.restricted.inverse_quadratic",
           restricted.inverseQuadratic);
    emit(key + ".open.restricted", restricted.inertia);
    if (!open.inertia().negative) {
        ::emit(key + ".open.log_kernel", open.logFixedEndpointKernel(hbar));
        const auto reference = gaussian::exactSegment(hessian(0, softening),
                                                      open.duration());
        const gaussian::Factorization whole({reference});
        ::emit(key + ".open.density_ratio.action", .37);
        ::emit(key + ".open.density_ratio",
               gaussian::logRestrictedDensityRatio(whole, restricted, .37,
                                                   hbar));
    }

    M twist = M::Identity(d, d);
    twist(0, 0) = twist(1, 1) = .6;
    twist(0, 1) = -.8;
    twist(1, 0) = .8;
    M normals(total, 2);
    for (Eigen::Index i = 0; i < total; ++i) {
        normals(i, 0) = 1. / double(i + 1);
        normals(i, 1) = std::cos(double(2 * i));
    }
    normals = M(Eigen::HouseholderQR<M>(normals).householderQ() *
                M::Identity(total, 2));
    M features(total, 2);
    for (Eigen::Index i = 0; i < total; ++i)
        for (Eigen::Index j = 0; j < 2; ++j)
            features(i, j) = std::sin(double(1 + i * (j + 1)));
    ::emit(key + ".normals", normals);
    ::emit(key + ".features", features);
    for (const bool twisted: {false, true}) {
        const M boundary = twisted ? twist : M(M::Identity(d, d));
        const std::string name = key + (twisted ? ".twisted" : ".periodic");
        ::emit(name + ".twist", boundary);
        const auto trace = gaussian::traceDeterminant(links, boundary);
        ::emit(name + ".trace.log_abs_det", *trace.logAbsNormalizedDet);
        emit(name + ".trace", trace.inertia);
        for (const Eigen::Index k: {1, 2}) {
            const std::string at =
                name + ".restricted." + std::to_string(int(k));
            const M n = normals.leftCols(k);
            const auto result =
                gaussian::restrictedTraceDeterminant(links, boundary, n);
            ::emit(at + ".log_abs_det", *result.logAbsNormalizedDet);
            emit(at, result.inertia);
            if (!result.inertia.negative)
                ::emit(at + ".log_density", result.logPositiveDensity(hbar));
            const auto solved = gaussian::solveRestrictedTraceKernel(
                links, boundary, n, features);
            ::emit(at + ".values", solved.values);
            ::emit(at + ".multipliers", solved.multipliers);
            ::emit(at + ".inverse_projection",
                   gaussian::restrictedTraceInverseProjection(links, boundary,
                                                              n, features)
                       .inverse);
            if (!result.inertia.negative)
                ::emit(at + ".covariance",
                       gaussian::restrictedTraceCovarianceProjection(
                           links, boundary, n, features, hbar)
                           .covariance);
            const auto diagonal = gaussian::restrictedTraceInverseDiagonalBlocks(
                links, n, boundary);
            for (std::size_t j = 0; j < diagonal.blocks.size(); ++j)
                ::emit(at + ".inverse_block." + std::to_string(j),
                       diagonal.blocks[j]);
        }
    }
    const auto diagonal = gaussian::restrictedTraceInverseDiagonalBlocks(
        links, normals, M::Identity(d, d));
    M measured = M::Zero(d, 1);
    measured << .6, 0., .8;
    const auto influence = gaussian::nodalCurvatureRateInfluence(
        diagonal.blocks[1], .45, measured);
    ::emit(key + ".influence.measured", measured);
    ::emit(key + ".influence.gradient", influence.logGaussianRateGradient);
    ::emit(key + ".influence.unmeasured", influence.unmeasuredGradient);
    ::emit(key + ".influence.direction", influence.unmeasuredDirection);
    ::emit(key + ".influence.largest", influence.largestAbsoluteInfluence);
    ::emit(key + ".influence.frobenius", influence.frobeniusInfluence);
}

// One link closing on itself, where both ends share the only node.
void single(double hbar)
{
    const M h = hessian(1, 0.);
    const std::vector<gaussian::Segment> links{gaussian::exactSegment(h, .9)};
    ::emit("single.hessian", h);
    M twist = M::Identity(3, 3);
    twist(0, 0) = twist(1, 1) = .6;
    twist(0, 1) = -.8;
    twist(1, 0) = .8;
    ::emit("single.twist", twist);
    ::emit("single.trace.log_abs_det",
           *gaussian::traceDeterminant(links, twist).logAbsNormalizedDet);
    M normal(3, 1);
    normal << 2. / 3, -1. / 3, 2. / 3;
    ::emit("single.normal", normal);
    const auto result =
        gaussian::restrictedTraceDeterminant(links, twist, normal);
    ::emit("single.restricted.log_abs_det", *result.logAbsNormalizedDet);
    ::emit("single.restricted.log_density", result.logPositiveDensity(hbar));
}

void links()
{
    const M stable = hessian(0, 0.), unstable = hessian(2, 1.6);
    ::emit("link.stable", stable);
    ::emit("link.unstable", unstable);
    emit("link.exact.short", gaussian::exactSegment(unstable, 2e-4));
    const auto near = gaussian::exactSegment(unstable, 1.1);
    emit("link.exact.unstable", near);
    ::emit("link.exact.unstable.caustic", near.minimumCausticDistance);
    const auto fitted = frequencyFittedKinetic(unstable, 1.1);
    emit("link.fitted.unstable", fitted);
    ::emit("link.fitted.unstable.caustic", fitted.minimumCausticDistance);
    const V left = (V(3) << .3, -.2, .5).finished(),
            right = (V(3) << -.1, .4, .2).finished();
    auto quartic = [&](const V &q) {
        const V kq = stable * q;
        return PotentialEvaluation{
            .5 * q.dot(kq) + .7 * q.array().pow(4).sum(),
            V(kq + V(2.8 * q.array().pow(3).matrix()))};
    };
    auto curvature = [&](const V &q) {
        M h = stable;
        h.diagonal() += V(8.4 * q.array().square().matrix());
        return h;
    };
    ::emit("link.left", left);
    ::emit("link.right", right);
    for (const bool residual: {true, false}) {
        const std::string name =
            residual ? "link.residual" : "link.fitted_kinetic";
        const HarmonicReference reference(
            residual ? stable : unstable, .8,
            residual ? ReferenceDiscretization::SymmetricResidual
                     : ReferenceDiscretization::FrequencyFittedKinetic);
        const auto value = reference.evaluate(left, right, quartic(left),
                                              quartic(right), .25);
        ::emit(name + ".action", value.action);
        ::emit(name + ".left_gradient", value.leftGradient);
        ::emit(name + ".right_gradient", value.rightGradient);
        emit(name + ".quadratic",
             reference.quadratic(curvature(left), curvature(right)));
    }
}

void baths()
{
    // One unstable direction, turned away from the coordinate axes.
    M axes(4, 4);
    axes << .5, .5, .5, .5, .5, -.5, .5, -.5, .5, .5, -.5, -.5, .5, -.5, -.5,
        .5;
    const M saddle =
        axes * V((V(4) << -3., 1., 4., 9.).finished()).asDiagonal() *
        axes.transpose();
    M one(4, 1), two(4, 2);
    one << .6, .5, .4, .5;
    two << .6, .1, .5, .3, .4, -.7, .5, .2;
    ::emit("bath.saddle", saddle);
    ::emit("bath.one", one);
    ::emit("bath.two", two);
    ::emit("bath.stationary", stationaryBathReference(saddle, one));
    ::emit("bath.bounded.one", boundedStationaryBathReference(saddle, one));
    ::emit("bath.bounded.two", boundedStationaryBathReference(saddle, two));
}
}  // namespace

int main()
{
    const double hbar = .06465415129579072;
    ::emit("hbar", hbar);
    const std::vector<double> durations{.3, .5, .2, .4, .6};
    ::emit("durations", durations);
    links();
    chain("stable", 0., durations, hbar);
    chain("saddle", 2.4, durations, hbar);
    single(hbar);
    baths();
    return 0;
}
