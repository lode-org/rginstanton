// Rates and densities from sums over closed loops.
#include <cmath>
#include <utility>

#include "emit.hpp"
#include "gpr/quantum/ConstrainedFamilyRate.h"
#include "gpr/quantum/ConstrainedQuantumProfile.h"
#include "gpr/quantum/SaddleFamilyRate.h"

using namespace gpr::quantum;
using M = Eigen::MatrixXd;
using V = Eigen::VectorXd;

namespace {
const double planck = .3, wellAction = .2;
const std::vector<double> durations{.3, .5, .2, .4};
const M same = M::Identity(2, 2);

// Four exact links of two coordinates. The curvature of the first coordinate
// starts at `floor` and grows from link to link.
std::vector<gaussian::Segment> loop(const std::string &key, double floor)
{
    std::vector<V> hessians;
    std::vector<gaussian::Segment> links;
    for (std::size_t j = 0; j < durations.size(); ++j) {
        const M hessian =
            (M(2, 2) << floor + .1 * double(j), .2, .2, 3. + double(j))
                .finished();
        hessians.push_back(hessian.reshaped());
        links.push_back(gaussian::exactSegment(hessian, durations[j]));
    }
    ::emit(key + ".hessians", hessians);
    return links;
}
// Orthonormal directions over the eight coordinates.
V wave(int order)
{
    V out(8);
    for (Eigen::Index i = 0; i < 8; ++i)
        out[i] = .5 * std::cos(std::acos(-1.) * order * double(2 * i + 1) / 16.);
    return out;
}
// A direction that turns from one to another, and its derivative.
std::pair<V, V> turned(int from, int to, double angle)
{
    return {std::cos(angle) * wave(from) + std::sin(angle) * wave(to),
            std::cos(angle) * wave(to) - std::sin(angle) * wave(from)};
}

void saddles()
{
    const auto well = gaussian::traceDeterminant(loop("well", 1.), same);
    ::emit("well.action", wellAction);
    ::emit("well.log_det", *well.logAbsNormalizedDet);
    std::vector<SaddleFamilyPoint> line;
    std::vector<ConstrainedFamilyPoint> surface;
    for (int i = 0; i < 3; ++i) {
        const std::string key = "saddle." + std::to_string(i);
        const double action = 1.1 + .2 * i, weight = .2 + .1 * i;
        const auto links = loop(key, -6. + .5 * i);
        const auto [n, turn] = turned(1, 3, .4 + .3 * i);
        const auto [m, lean] = turned(2, 5, .9 - .2 * i);
        const M targets =
            (M(2, 2) << .6 - .1 * i, .1, -.2, .5 + .1 * i).finished();
        V point(8);
        for (Eigen::Index c = 0; c < 8; ++c)
            point[c] = std::sin(.4 + .3 * i + .7 * double(c));
        M normals(8, 2), first = M::Zero(8, 2), second = M::Zero(8, 2);
        normals << n, m;
        first.col(0) = turn;
        second.col(1) = lean;
        ::emit(key + ".action", action);
        ::emit(key + ".weight", weight);
        ::emit(key + ".point", M(point));
        ::emit(key + ".normals", normals);
        ::emit(key + ".first_derivative", first);
        ::emit(key + ".second_derivative", second);
        ::emit(key + ".target_derivatives", targets);

        line.push_back({action, weight,
                        phasePlaneJacobian(n, turn, targets(0, 0), point),
                        gaussian::restrictedTraceDeterminant(links, same, n)});
        surface.push_back(
            {action, weight,
             logConstraintFamilyJacobian(normals, {first, second}, targets,
                                         point),
             gaussian::restrictedTraceDeterminant(links, same, normals)});
        ::emit(key + ".line.log_jacobian", std::log(line.back().phaseJacobian));
        ::emit(key + ".line.log_det",
               *line.back().fluctuations.logAbsNormalizedDet);
        ::emit(key + ".surface.log_jacobian",
               surface.back().logParameterJacobian);
        ::emit(key + ".surface.log_det",
               *surface.back().fluctuations.logAbsNormalizedDet);
    }
    ::emit("line.log_rate",
           logImFSaddleFamilyRate(wellAction, well, line, planck, 2.));
    ::emit("line.log_rate_of_first",
           logImFSaddleFamilyRate(wellAction, well, {line[0]}, planck));
    ::emit("surface.log_rate", logImFConstrainedFamilyRate(
                                   wellAction, well, surface, 2, planck, 2.));
}

void densities()
{
    double duration = 0;
    for (const double h: durations) duration += h;
    const double beta = duration / planck, size = std::hypot(1.7, .4);
    M gradients(8, 2), normals(8, 2);
    gradients << 1.7 * wave(1) + .4 * wave(2), .9 * wave(2);
    normals << gradients.col(0) / size, (1.7 * wave(2) - .4 * wave(1)) / size;
    ::emit("density.beta", beta);
    ::emit("density.gradients", gradients);
    ::emit("density.normals", normals);
    std::vector<ConstrainedQuantumBandBranch> one, both;
    for (int i = 0; i < 3; ++i) {
        const std::string key = "density." + std::to_string(i);
        const double action = .3 + .05 * i, weight = .2 + .1 * i;
        const auto links = loop(key, .4 + .2 * i);
        ::emit(key + ".action", action);
        ::emit(key + ".weight", weight);
        one.push_back(affineConstrainedQuantumBandBranch(
            action,
            gaussian::restrictedTraceDeterminant(links, same,
                                                 M(normals.leftCols(1))),
            M(gradients.leftCols(1)), weight));
        both.push_back(affineConstrainedQuantumBandBranch(
            action, gaussian::restrictedTraceDeterminant(links, same, normals),
            gradients, weight));
    }
    ::emit("density.one.log_jacobian", one[0].logCoareaJacobian);
    ::emit("density.both.log_jacobian", both[0].logCoareaJacobian);
    const double all = logConstrainedQuantumBandWeight(one, beta, planck),
                 first = logConstrainedQuantumBandWeight({one[0]}, beta, planck);
    ::emit("density.one.log_weight", all);
    ::emit("density.one.log_weight_of_first", first);
    ::emit("density.both.log_weight",
           logConstrainedQuantumBandWeight(both, beta, planck));
    ::emit("density.free_energy",
           constrainedQuantumBandFreeEnergyDifference(all, first, beta));
}
}  // namespace

int main()
{
    ::emit("hbar", planck);
    ::emit("durations", durations);
    saddles();
    densities();
}
