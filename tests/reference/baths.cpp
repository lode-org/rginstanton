// Reference values for the harmonic bath, its ring kernel and the influence.
#include <Eigen/LU>
#include <cmath>

#include "emit.hpp"
#include "gpr/quantum/GaussianInfluenceFunctional.h"
#include "gpr/quantum/HarmonicBathResponse.h"
#include "gpr/quantum/RingBathKernel.h"

namespace {
using Matrix = Eigen::MatrixXd;
using Vector = Eigen::VectorXd;

void bath(Matrix& stiffness, Matrix& coupling)
{
    constexpr Eigen::Index n = 6, r = 2;
    Matrix factor = Matrix::Zero(n, n);
    coupling = Matrix::Zero(n, r);
    for (Eigen::Index row = 0; row < n; ++row) {
        factor(row, row) = .4 + .04 * row;
        if (row) factor(row, row - 1) = .17;
        for (Eigen::Index column = 0; column < r; ++column)
            coupling(row, column) = std::sin(.19 * (row + 1) * (column + 1)) +
                                    .1 * std::cos(.31 * (row + column + 1));
    }
    stiffness = factor * factor.transpose() + .3 * Matrix::Identity(n, n);
}
}  // namespace

int main()
{
    Matrix stiffness, coupling;
    bath(stiffness, coupling);
    gpr::quantum::bathresponse::Model model{stiffness, coupling};
    const double shift = .8;
    emit("response.stiffness", stiffness);
    emit("response.coupling", coupling);
    emit("response.shift", shift);
    emit("response.value", model.response(shift));
    Matrix pencil = model.gleDrift();
    pencil.diagonal().array() += std::sqrt(shift);
    const Matrix transfer =
        model.gleOutput() * pencil.partialPivLu().solve(model.gleInput());
    emit("response.transfer", .5 * (transfer + transfer.transpose()));

    const auto full = gpr::quantum::bathresponse::boundResponse(
        coupling, Matrix::Identity(stiffness.rows(), stiffness.rows()), stiffness,
        .3, shift);
    emit("response.full.lower", full.lower);
    emit("response.full.upper", full.upper);

    constexpr Eigen::Index kept = 3;
    Matrix basis = Matrix::Zero(stiffness.rows(), kept);
    for (Eigen::Index row = 0; row < kept; ++row) basis(row, row) = 1;
    Matrix embedded = Matrix::Zero(stiffness.rows(), coupling.cols());
    embedded.topRows(kept) = coupling.topRows(kept);
    const Matrix action = stiffness * basis;
    const auto partial = gpr::quantum::bathresponse::boundResponse(
        embedded, basis, action, .3, .5);
    emit("bound.coupling", embedded);
    emit("bound.basis", basis);
    emit("bound.action", action);
    emit("bound.alpha", .3);
    emit("bound.shift", .5);
    emit("bound.lower", partial.lower);
    emit("bound.upper", partial.upper);
    emit("bound.singular", partial.residualSingularValues.transpose());

    const auto shifts = gpr::quantum::ringbath::matsubaraShifts(6, .35, 1);
    emit("kernel.shifts", shifts);
    const auto kernel = gpr::quantum::ringbath::boundKernel(
        gpr::quantum::ringbath::Potential::Relaxed, coupling,
        Matrix::Identity(stiffness.rows(), stiffness.rows()), stiffness, .3,
        shifts);
    for (std::size_t k = 0; k < kernel.lower.size(); ++k) {
        emit("kernel.lower." + std::to_string(k), kernel.lower[k]);
        emit("kernel.upper." + std::to_string(k), kernel.upper[k]);
    }
    const auto blocks = kernel.midpoint();
    emit("kernel.ring", gpr::quantum::ringbath::ringMatrix(blocks, 6));
    emit("kernel.weight0", gpr::quantum::ringbath::modeWeight(0, 2, 6));
    emit("kernel.weight1", gpr::quantum::ringbath::modeWeight(1, 2, 6));

    Matrix reference = Matrix::Zero(5, 5), projection = Matrix::Zero(5, 3),
          curvature = Matrix::Zero(3, 3);
    Vector source(3);
    for (int row = 0; row < 5; ++row)
        for (int column = 0; column < 5; ++column)
            reference(row, column) =
                row == column ? 2. + .1 * row : .01 / (1 + std::abs(row - column));
    for (int row = 0; row < 5; ++row)
        for (int column = 0; column < 3; ++column)
            projection(row, column) =
                (row == column ? 1. : 0.) + .1 * (column + 1.) / (row + 1.);
    for (int row = 0; row < 3; ++row)
        for (int column = 0; column < 3; ++column)
            curvature(row, column) = row == column ? (row == 1 ? .4 : -.15)
                                                   : .02 / (1 + std::abs(row - column));
    source << .1, .2, .3;
    const Matrix projected =
        projection.transpose() * reference.ldlt().solve(projection);
    const auto influence =
        gaussianinfluence::evaluate(projected, curvature, source, .73);
    emit("influence.reference", projected);
    emit("influence.curvature", curvature);
    emit("influence.source", source);
    emit("influence.hbar", .73);
    emit("influence.action", influence.action);
    emit("influence.mean", influence.mean);
    emit("influence.response", influence.response);
    const Matrix identity = Matrix::Identity(3, 3);
    const Matrix derivative = .2 * identity + .1 * curvature;
    emit("influence.gradient",
         gaussianinfluence::coordinateGradient(influence, derivative, .3 * source,
                                               .73));
    emit("influence.hessian",
         gaussianinfluence::coordinateHessian(influence, derivative, .3 * source,
                                              derivative, .3 * source,
                                              Matrix::Zero(3, 3), Vector::Zero(3),
                                              .73));

    constexpr Eigen::Index beads = 4;
    gpr::quantum::ratepost::Ring ring;
    ring.betaN = .25;
    ring.beads = {Vector::Constant(1, 0.), Vector::Constant(1, .5),
                  Vector::Constant(1, 0.), Vector::Constant(1, -.5)};
    Matrix axes(4, 4);
    axes << 1, 0, 1, 0, 0, 1, 0, 1, -1, 0, 1, 0, 0, -1, 0, 1;
    // Columns are not yet normalized; the construction below replaces this.
    Vector phase(4), unstable(4), even(4), odd(4);
    phase << 1, 0, -1, 0;
    unstable << 0, 1, 0, -1;
    even << 1, 0, 1, 0;
    odd << 0, 1, 0, 1;
    phase.normalize();
    unstable.normalize();
    even.normalize();
    odd.normalize();
    Matrix hessian = 1e-8 * phase * phase.transpose() -
                     unstable * unstable.transpose() + 2 * even * even.transpose() +
                     3 * odd * odd.transpose();
    ring.hessian = hessian;
    auto trace = [](const Vector&, const Matrix&) { return Vector::Zero(1); };
    const auto weights = gpr::quantum::ratepost::logRateWeights(ring, trace);
    std::vector<Matrix> lower{Matrix::Zero(1, 1), Matrix::Constant(1, 1, .2),
                              Matrix::Constant(1, 1, .5)};
    std::vector<Matrix> upper{Matrix::Zero(1, 1), Matrix::Constant(1, 1, .25),
                              Matrix::Constant(1, 1, .7)};
    gpr::quantum::ringbath::Kernel box;
    box.potential = gpr::quantum::ringbath::Potential::Relaxed;
    box.lower = lower;
    box.upper = upper;
    const auto sensitivity =
        gpr::quantum::ringbath::logRateSensitivity(ring, weights, box);
    Matrix beadsMatrix(4, 1);
    for (Eigen::Index bead = 0; bead < beads; ++bead)
        beadsMatrix(bead, 0) = ring.beads[static_cast<std::size_t>(bead)](0);
    emit("sensitivity.beads", beadsMatrix);
    emit("sensitivity.beta", ring.betaN);
    emit("sensitivity.channels", weights.channels);
    emit("sensitivity.pseudoinverse", weights.pseudoInverse);
    for (std::size_t k = 0; k < lower.size(); ++k) {
        emit("sensitivity.lower." + std::to_string(k), lower[k]);
        emit("sensitivity.upper." + std::to_string(k), upper[k]);
    }
    emit("sensitivity.half", sensitivity.halfWidth);
    emit("sensitivity.action.lower", sensitivity.actionLower);
    emit("sensitivity.action.upper", sensitivity.actionUpper);
    emit("sensitivity.weight", sensitivity.ringWeight);
    return 0;
}
