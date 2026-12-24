// Rates through stationary rings of a molecule and of a channel, their answer
// to an error of the surface and the widths of the rings.
#include <Eigen/Eigenvalues>
#include <Eigen/Geometry>
#include <Eigen/LU>
#include <algorithm>
#include <cmath>
#include <functional>
#include <numbers>
#include <stdexcept>
#include <string>

#include "emit.hpp"
#include "gpr/quantum/InstantonRatePosterior.h"
#include "gpr/quantum/MolecularBlockRate.h"
#include "gpr/quantum/RingCentroidSpread.h"

using namespace gpr::quantum;
using M = Eigen::MatrixXd;
using V = Eigen::VectorXd;

namespace {
const double planck = .7;

// A surface in mass-weighted coordinates. `bent` is the gradient of
// tr(A hessian) for a symmetric A.
struct Surface
{
    std::function<double(const V &)> energy;
    std::function<V(const V &)> gradient;
    std::function<M(const V &)> hessian;
    ratepost::CurvatureTraceGradient bent;
};

V stacked(const std::vector<V> &nodes)
{
    const Eigen::Index d = nodes.front().size();
    V out(d * static_cast<Eigen::Index>(nodes.size()));
    for (std::size_t j = 0; j < nodes.size(); ++j)
        out.segment(static_cast<Eigen::Index>(j) * d, d) = nodes[j];
    return out;
}
std::vector<V> flat(const std::vector<M> &blocks)
{
    std::vector<V> out;
    for (const M &block: blocks) out.push_back(block.reshaped());
    return out;
}

// Gradient of U = sum_j |q[j + 1] - q[j]|^2 / 2 h^2 + V(q[j]).
V ringForce(const Surface &surface, const std::vector<V> &q, double h)
{
    const std::size_t n = q.size();
    std::vector<V> out;
    for (std::size_t j = 0; j < n; ++j)
        out.push_back(
            (2 * q[j] - q[(j + 1) % n] - q[(j + n - 1) % n]) / (h * h) +
            surface.gradient(q[j]));
    return stacked(out);
}
M ringHessian(const Surface &surface, const std::vector<V> &q, double h)
{
    const auto n = static_cast<Eigen::Index>(q.size());
    const Eigen::Index d = q.front().size();
    const M spring = M::Identity(d, d) / (h * h);
    M out = M::Zero(n * d, n * d);
    for (Eigen::Index j = 0; j < n; ++j) {
        const Eigen::Index next = (j + 1) % n;
        out.block(j * d, j * d, d, d) +=
            2 * spring + surface.hessian(q[static_cast<std::size_t>(j)]);
        out.block(j * d, next * d, d, d) -= spring;
        out.block(next * d, j * d, d, d) -= spring;
    }
    return out;
}

// q[j + 1] - q[j - 1] over all nodes, across the columns of `rigid`.
V along(const std::vector<V> &q, const M &rigid)
{
    const std::size_t n = q.size();
    std::vector<V> out;
    for (std::size_t j = 0; j < n; ++j)
        out.push_back(q[(j + 1) % n] - q[(j + n - 1) % n]);
    V tangent = stacked(out);
    for (int repeat = 0; repeat < 2; ++repeat)
        tangent -= rigid * (rigid.transpose() * tangent);
    return tangent;
}

// `a` across the columns of `kept`, and the identity along them.
M held(const M &a, const M &kept)
{
    const M across =
        M::Identity(a.rows(), a.cols()) - kept * kept.transpose();
    return across * a * across + kept * kept.transpose();
}

// Newton's method for a stationary ring next to `q`, written with the Hessians
// at its nodes. `rigid` gives the rigid motions of a ring.
std::vector<V> stationary(const std::string &key, const Surface &surface,
                          std::vector<V> q, double h,
                          const std::function<M(const std::vector<V> &)> &rigid)
{
    const Eigen::Index d = q.front().size();
    for (int count = 0;; ++count) {
        const V force = ringForce(surface, q, h);
        if (force.cwiseAbs().maxCoeff() < 1e-13) break;
        if (count == 200) throw std::runtime_error("no ring for " + key);
        const M motions = rigid(q);
        M kept(force.size(), motions.cols() + 1);
        kept << motions, along(q, motions).normalized();
        V step = held(ringHessian(surface, q, h), kept)
                     .partialPivLu()
                     .solve(force - kept * (kept.transpose() * force));
        step *= std::min(1., .3 / step.norm());
        for (std::size_t j = 0; j < q.size(); ++j)
            q[j] -= step.segment(static_cast<Eigen::Index>(j) * d, d);
    }
    ::emit(key + ".path", q);
    std::vector<M> hessians;
    for (const V &node: q) hessians.push_back(surface.hessian(node));
    ::emit(key + ".hessians", flat(hessians));
    return q;
}

double action(const Surface &surface, const std::vector<V> &q, double h)
{
    double out = 0;
    for (std::size_t j = 0; j < q.size(); ++j)
        out += (q[(j + 1) % q.size()] - q[j]).squaredNorm() / (2 * h) +
               h * surface.energy(q[j]);
    return out;
}

// The derivative in the nodes of what `logRateWeights` does not know: the
// speed of the ring is the root of the mean square of its links, not their
// mean, and the plane of the phase turns with the ring.
V factorGradient(const std::vector<V> &q, const V &tangent, const V &turned)
{
    const std::size_t n = q.size();
    const Eigen::Index d = q.front().size();
    double length = 0, square = 0;
    for (std::size_t j = 0; j < n; ++j) {
        const double link = (q[(j + 1) % n] - q[j]).norm();
        length += link;
        square += link * link;
    }
    V out(tangent.size());
    for (std::size_t j = 0; j < n; ++j) {
        const std::size_t after = (j + 1) % n, before = (j + n - 1) % n;
        const V next = q[after] - q[j], last = q[j] - q[before];
        const auto at = [&](std::size_t k) {
            return turned.segment(static_cast<Eigen::Index>(k) * d, d);
        };
        out.segment(static_cast<Eigen::Index>(j) * d, d) =
            (last - next) / square -
            (last.normalized() - next.normalized()) / length +
            (at(before) - at(after)) / tangent.norm();
    }
    return out;
}

// Weights of a ring whose phase is held on the plane across its tangent.
// `volume` is the derivative of the volume of its orbit.
ratepost::Weights onPlane(ratepost::Ring ring,
                          const ratepost::CurvatureTraceGradient &bent,
                          const V &volume)
{
    const M rigid = ring.excludedModes.size() == 0
                        ? M(M::Zero(ring.hessian.rows(), 0))
                        : ring.excludedModes;
    const V tangent = along(ring.beads, rigid), normal = tangent.normalized();
    const V bend = ring.hessian * normal;
    ring.hessian = held(ring.hessian, normal);
    const M inverse = ratepost::logRateWeights(ring, bent).pseudoInverse;
    ring.logFactorGradient =
        factorGradient(ring.beads, tangent, inverse * bend) + volume;
    return ratepost::logRateWeights(ring, bent);
}

void emit(const std::string &key, const ratepost::Weights &weights,
          const ratepost::CurvatureTraceGradient &bent,
          const std::vector<V> &sites, double betaN)
{
    ::emit(key + ".channels", M(weights.channels.transpose()));
    ::emit(key + ".curvatures", flat(weights.curvature));
    ::emit(key + ".unstable", weights.negativeEigenvalue);
    // The curvature weights of the nodes are -1/2 and those of the well 1/2
    // times the sums of diagonal blocks to which `bent` is applied.
    std::vector<V> traces, pushes;
    const auto n = static_cast<std::size_t>(weights.pseudoInverse.rows() /
                                            sites[0].size());
    for (std::size_t s = 0; s < sites.size(); ++s)
        traces.push_back(
            bent(sites[s], (s < n ? -2 : 2) * weights.curvature[s]));
    ::emit(key + ".traces", traces);
    for (std::size_t j = 0; j < n; ++j)
        pushes.push_back((.7 * sites[j].array() + .2 * double(j)).sin());
    ::emit(key + ".pushes", pushes);
    ::emit(key + ".second_order",
           ratepost::secondOrderExponent(weights, betaN, pushes));
}

// A positive covariance of `count` numbers.
M covariance(Eigen::Index count)
{
    return M::NullaryExpr(count, count, [](Eigen::Index a, Eigen::Index b) {
        return std::exp(-.1 * std::abs(double(a - b)));
    });
}

const V masses = (V(9) << 3, 3, 3, 5, 5, 5, .5, .5, .5).finished();
const V roots = masses.cwiseSqrt();

// Second derivative of the squared distance of two atoms.
M squared(int a, int b)
{
    M apart = M::Zero(3, 9);
    for (int i = 0; i < 3; ++i) {
        apart(i, 3 * a + i) = 1 / roots[3 * a];
        apart(i, 3 * b + i) = -1 / roots[3 * b];
    }
    return 2 * apart.transpose() * apart;
}
// Two heavy atoms and a light one between them. The squared distances s hold
// s01 = 4 and s02 + s12 = 3.38, and the light atom leaves the middle along
// y = (s02 - s12) / 2.4 with the energy y^2 (1 - y) / 2.
Surface threeAtoms()
{
    const std::vector<M> forms{squared(0, 1), squared(0, 2) + squared(1, 2),
                               (squared(0, 2) - squared(1, 2)) / 2.4};
    // The energy as a function of each of the three, with its derivatives.
    const auto parts = [forms](const V &q) {
        const double heavy = .5 * q.dot(forms[0] * q) - 4,
                     sum = .5 * q.dot(forms[1] * q) - 3.38,
                     y = .5 * q.dot(forms[2] * q);
        M out(3, 4);
        out << .25 * heavy * heavy, .5 * heavy, .5, 0,  //
            .5 * sum * sum, sum, 1, 0,                  //
            .5 * y * y * (1 - y), y * (1 - 1.5 * y), 1 - 3 * y, -3;
        return out;
    };
    Surface out;
    out.energy = [parts](const V &q) { return parts(q).col(0).sum(); };
    out.gradient = [forms, parts](const V &q) {
        const M p = parts(q);
        V slope = V::Zero(q.size());
        for (int m = 0; m < 3; ++m) slope += p(m, 1) * (forms[m] * q);
        return slope;
    };
    out.hessian = [forms, parts](const V &q) {
        const M p = parts(q);
        M bend = M::Zero(q.size(), q.size());
        for (int m = 0; m < 3; ++m) {
            const V u = forms[m] * q;
            bend += p(m, 1) * forms[m] + p(m, 2) * u * u.transpose();
        }
        return bend;
    };
    out.bent = [forms, parts](const V &q, const M &a) {
        const M p = parts(q);
        V slope = V::Zero(q.size());
        for (int m = 0; m < 3; ++m) {
            const V u = forms[m] * q, au = a * u;
            slope += (p(m, 2) * a.cwiseProduct(forms[m]).sum() +
                      p(m, 3) * u.dot(au)) *
                         u +
                     2 * p(m, 2) * (forms[m] * au);
        }
        return slope;
    };
    return out;
}
// The molecule at y with the other variables at rest, turned and shifted.
V placed(double y)
{
    const double across = std::sqrt(.69 - .36 * y * y);
    const Eigen::Matrix3d turn =
        Eigen::AngleAxisd(.7, Eigen::Vector3d(1, 2, 3).normalized())
            .toRotationMatrix();
    V x(9);
    x << -1, 0, 0, 1, 0, 0, .6 * y, across, 0;
    for (int a = 0; a < 3; ++a)
        x.segment<3>(3 * a) =
            Eigen::Vector3d(turn * x.segment<3>(3 * a)) +
            Eigen::Vector3d(.3, -.2, .5);
    return x;
}
// Derivative of half the logarithm of the determinant of inertia of all atoms
// of all nodes, for mass-weighted nodes.
V inertiaGradient(const std::vector<V> &q)
{
    V body = stacked(q);
    const Eigen::Index atoms = body.size() / 3;
    Eigen::Vector3d centre = Eigen::Vector3d::Zero();
    double total = 0;
    for (Eigen::Index a = 0; a < atoms; ++a) {
        const double root = roots[3 * a % 9];
        centre += root * body.segment<3>(3 * a);
        total += root * root;
    }
    Eigen::Matrix3d inertia = Eigen::Matrix3d::Zero();
    for (Eigen::Index a = 0; a < atoms; ++a) {
        body.segment<3>(3 * a) -= roots[3 * a % 9] * centre / total;
        const Eigen::Vector3d r = body.segment<3>(3 * a);
        inertia += r.squaredNorm() * Eigen::Matrix3d::Identity() -
                   r * r.transpose();
    }
    const Eigen::Matrix3d inverse = inertia.inverse();
    V out(body.size());
    for (Eigen::Index a = 0; a < atoms; ++a) {
        const Eigen::Vector3d r = body.segment<3>(3 * a);
        out.segment<3>(3 * a) = inverse.trace() * r - inverse * r;
    }
    return out;
}

void molecule()
{
    const Surface surface = threeAtoms();
    const double duration = 5, beta = duration / planck, ways = 2;
    const std::size_t n = 12;
    const double h = duration / double(n);
    ::emit("molecule.masses", M(masses.transpose()));
    ::emit("molecule.duration", duration);
    ::emit("molecule.equivalent", ways);

    // The two stationary geometries and their harmonic partition functions.
    std::vector<V> curvatures;
    std::vector<double> inertia, energies;
    for (const auto &[name, y]:
         {std::pair<std::string, double>{"well", 0.}, {"saddle", 2. / 3.}}) {
        const std::string key = "molecule." + name;
        const V x = placed(y), q = roots.cwiseProduct(x);
        const M rigid = molecularRigidModes(x, masses),
                inner = molecularInternalBasis(x, masses);
        const M hessian = surface.hessian(q);
        curvatures.push_back(Eigen::SelfAdjointEigenSolver<M>(
                                 M(inner.transpose() * hessian * inner))
                                 .eigenvalues());
        inertia.push_back(molecularLogInertiaDeterminant(x, masses));
        energies.push_back(surface.energy(q));
        ::emit(key + ".position", M(q.transpose()));
        ::emit(key + ".energy", energies.back());
        ::emit(key + ".hessian", hessian);
        ::emit(key + ".rigid", M(rigid * rigid.transpose()));
        ::emit(key + ".inner", M(inner * inner.transpose()));
        ::emit(key + ".log_inertia", inertia.back());
    }
    const V &well = curvatures[0], &saddle = curvatures[1];
    const double beads =
        molecularLogHarmonicRingPartition(well, n, beta, planck);
    // This function wants one negative curvature, which it leaves out.
    V bound(well.size() + 1);
    bound << -1, well;
    const double rest =
                     molecularLogTstVibrationalPartition(bound, beta, planck),
                 top =
                     molecularLogTstVibrationalPartition(saddle, beta, planck);
    ::emit("molecule.well.log_ring_partition", beads);
    ::emit("molecule.well.log_partition", rest);
    ::emit("molecule.log_transition_state_rate",
           std::log(ways / (2 * std::numbers::pi * duration)) +
               .5 * (inertia[1] - inertia[0]) + top - rest -
               beta * (energies[1] - energies[0]));

    // The ring, from a bounce of the light atom.
    std::vector<V> q;
    for (std::size_t j = 0; j < n; ++j)
        q.push_back(roots.cwiseProduct(placed(
            .9 *
            std::pow(std::cosh(1.2 * (h * (double(j) + .5) - .5 * duration)),
                     -2))));
    const auto rigid = [n](const std::vector<V> &path) {
        return molecularRigidModes(
            stacked(path).cwiseQuotient(roots.replicate(n, 1)),
            masses.replicate(n, 1));
    };
    q = stationary("molecule.ring", surface, q, h, rigid);
    std::vector<V> x, gradients;
    std::vector<double> values;
    std::vector<M> physical;
    for (const V &node: q) {
        x.push_back(node.cwiseQuotient(roots));
        values.push_back(surface.energy(node));
        gradients.push_back(surface.gradient(node));
        physical.push_back(roots.asDiagonal() * surface.hessian(node) *
                           roots.asDiagonal());
    }
    const double moved = action(surface, q, h);
    ::emit("molecule.ring.energies", values);
    ::emit("molecule.ring.gradients", gradients);
    const double overWell = (moved - duration * energies[0]) / planck,
                 overSaddle = (moved - duration * energies[1]) / planck;

    // Its determinant from blocks, with the phase held on a plane.
    const auto blocks =
        molecularBlockFluctuations(x, masses, physical, beta, planck);
    const auto &signs = blocks.determinant.inertia;
    ::emit("molecule.block.inertia",
           std::vector<double>{double(signs.positive), double(signs.negative),
                               double(signs.zero)});
    ::emit("molecule.block.log_det", *blocks.determinant.logAbsNormalizedDet);
    ::emit("molecule.block.log_inertia",
           blocks.logRotationalInertiaDeterminant);
    ::emit("molecule.block.links", blocks.linkMassDisplacement);
    ::emit("molecule.block.phase_residual", blocks.phaseEquationResidual);
    ::emit("molecule.block.log_rate",
           molecularBlockLogUnimolecularRate(blocks, well, inertia[0], overWell,
                                             n, beta, planck, ways));
    ::emit("molecule.block.log_tunnelling",
           molecularBlockLogTunnelingFactor(blocks, saddle, inertia[1],
                                            overSaddle, beta, planck));

    // The same from all eigenvalues, without that of the phase.
    const auto modes =
        molecularRingFluctuations(x, masses, physical, beta, planck);
    ::emit("molecule.modes.eigenvalues", M(modes.eigenvalues.transpose()));
    ::emit("molecule.modes.phase",
           std::vector<double>{double(modes.phaseIndex), modes.phaseOverlap});
    ::emit("molecule.modes.log_rate",
           molecularLogUnimolecularRate(modes, well, inertia[0], overWell, n,
                                        beta, planck, ways));
    ::emit("molecule.modes.log_tunnelling",
           molecularLogTunnelingFactor(modes, saddle, inertia[1], overSaddle,
                                       beta, planck));

    // The answer of the rate to an error on the ring, and the widths.
    ratepost::Ring ring;
    ring.beads = q;
    ring.hessian = ringHessian(surface, q, h);
    ring.betaN = beta / double(n);
    ring.excludedModes = rigid(q);
    const auto weights = onPlane(ring, surface.bent, inertiaGradient(q));
    emit("molecule.response", weights, surface.bent, q, ring.betaN);
    auto spread = ringspread::instantonSpread(
        q, roots,
        held(ring.hessian, along(q, ring.excludedModes).normalized()),
        ring.betaN, ring.excludedModes);
    // From the order of the channels, components first, to that of the nodes.
    const auto sites = static_cast<Eigen::Index>(n);
    const M errors = covariance(10 * sites);
    const auto channel = [sites](Eigen::Index i) {
        return ratepost::siteChannel(sites, i / 9, i % 9);
    };
    const M forces = M::NullaryExpr(
        9 * sites, 9 * sites, [&](Eigen::Index a, Eigen::Index b) {
            return errors(channel(a), channel(b));
        });
    ringspread::addModelSpread(spread, weights.pseudoInverse, forces, roots);
    ::emit("molecule.spread.centroid", spread.centroid);
    ::emit("molecule.spread.orbit", spread.orbit);
    ::emit("molecule.spread.thermal", spread.thermal);
    ::emit("molecule.spread.physical", spread.physical());
    ::emit("molecule.spread.model", spread.model);
}

// A cubic well with a stiff second coordinate that bends its way out.
Surface channel()
{
    Surface out;
    out.energy = [](const V &q) {
        const double x = q[0], y = q[1];
        return x * x * (.5 - x / 3 + .3 * y) + 2 * y * y;
    };
    out.gradient = [](const V &q) {
        const double x = q[0], y = q[1];
        return V((V(2) << x * (1 - x + .6 * y), 4 * y + .3 * x * x).finished());
    };
    out.hessian = [](const V &q) {
        const double x = q[0], y = q[1];
        return M(
            (M(2, 2) << 1 - 2 * x + .6 * y, .6 * x, .6 * x, 4.).finished());
    };
    out.bent = [](const V &, const M &a) {
        return V((V(2) << -2 * a(0, 0) + .6 * (a(0, 1) + a(1, 0)), .6 * a(0, 0))
                     .finished());
    };
    return out;
}
// What changes the surface of the channel: cos(.7 x + .4 y) + .3 x y.
struct Change
{
    std::vector<double> energies;
    std::vector<V> gradients;
    std::vector<M> hessians;

    explicit Change(const std::vector<V> &sites)
    {
        for (const V &q: sites) {
            const double x = q[0], y = q[1], angle = .7 * x + .4 * y,
                         c = -std::cos(angle), t = -std::sin(angle);
            energies.push_back(.3 * x * y - c);
            gradients.push_back(
                (V(2) << .7 * t + .3 * y, .4 * t + .3 * x).finished());
            hessians.push_back((M(2, 2) << .49 * c, .28 * c + .3, .28 * c + .3,
                                .16 * c)
                                   .finished());
        }
    }
    double of(const ratepost::Weights &weights) const
    {
        const V own = Eigen::Map<const V>(
            energies.data(), static_cast<Eigen::Index>(energies.size()));
        return ratepost::firstOrder(
            weights, ratepost::packChannels(own, gradients), hessians);
    }
};

void channels()
{
    const Surface surface = channel();
    const double duration = 12;
    ::emit("channel.duration", duration);
    for (const std::size_t n: {16, 32}) {
        const std::string key = "channel." + std::to_string(n);
        const double h = duration / double(n);
        const V rest = V::Zero(2);
        std::vector<V> q;
        for (std::size_t j = 0; j < n; ++j) {
            const double wave =
                std::cos(2 * std::numbers::pi * double(j) / double(n));
            q.push_back(
                (V(2) << .55 + .45 * wave, -.05 - .03 * wave).finished());
        }
        q = stationary(key, surface, q, h, [](const std::vector<V> &path) {
            return M(M::Zero(2 * static_cast<Eigen::Index>(path.size()), 0));
        });
        ratepost::Ring ring;
        ring.beads = q;
        ring.hessian = ringHessian(surface, q, h);
        ring.reactant = rest;
        ring.reactantHessian = ringHessian(surface, std::vector<V>(n, rest), h);
        ring.reactantCurvature = surface.hessian(rest);
        ring.betaN = h / planck;
        std::vector<V> sites = q;
        sites.push_back(rest);
        const V none = V::Zero(ring.hessian.rows());
        const auto weights = onPlane(ring, surface.bent, none);
        emit(key, weights, surface.bent, sites, ring.betaN);
        ::emit(key + ".variance",
               ratepost::variance(
                   weights, covariance(3 * static_cast<Eigen::Index>(n + 1))));
        const Change change(sites);
        ::emit(key + ".extra.energies", change.energies);
        ::emit(key + ".extra.gradients", change.gradients);
        ::emit(key + ".extra.hessians", flat(change.hessians));
        ::emit(key + ".change", change.of(weights));
        // Without the plane, as users of the C++ code call it, and with the
        // speed of the ring in place of its length.
        ::emit(key + ".change_by_length",
               change.of(ratepost::logRateWeights(ring, surface.bent)));
        ring.logFactorGradient =
            factorGradient(q, along(q, M::Zero(none.size(), 0)), none);
        ::emit(key + ".change_by_speed",
               change.of(ratepost::logRateWeights(ring, surface.bent)));
    }
}
}  // namespace

int main()
{
    ::emit("hbar", planck);
    molecule();
    channels();
}
