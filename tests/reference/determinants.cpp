// Soft-mode partition functions and determinants without their zero modes.
#include "emit.hpp"
#include "gpr/quantum/SpectralDeterminant.h"

using namespace gpr::quantum::spectraldet;

int main()
{
    // Both sides of the switch from the library value to the asymptotic series.
    const std::vector<double> arguments{0.,  .01, .5,   3.,   12.,
                                        30., 49., 50.5, 200., 1e8};
    std::vector<double> values;
    for (const double z: arguments) values.push_back(scaledBesselI0(z));
    emit("bessel.argument", arguments);
    emit("bessel.value", values);

    const double volume = 2.5, temperature = .02;
    const std::vector<double> curvatures{0., 1e-6, .05, 1., 40.};
    Matrix modes(static_cast<Eigen::Index>(curvatures.size()), 3);
    for (std::size_t j = 0; j < curvatures.size(); ++j) {
        const auto mode = softModePartition(curvatures[j], volume, temperature);
        modes.row(static_cast<Eigen::Index>(j)) << mode.partition, mode.ratio,
            double(mode.harmonicRegime);
    }
    emit("soft_mode.volume", volume);
    emit("soft_mode.temperature", temperature);
    emit("soft_mode.curvature", curvatures);
    emit("soft_mode.partition_ratio_harmonic", modes);

    // The Laplacian of a closed chain has one zero mode, and the product of
    // its other eigenvalues is the square of the number of nodes.
    const int nodes = 24;
    std::vector<Eigen::Triplet<double>> entries;
    for (int i = 0; i < nodes; ++i) {
        entries.emplace_back(i, i, 2.);
        entries.emplace_back(i, (i + 1) % nodes, -1.);
        entries.emplace_back((i + 1) % nodes, i, -1.);
    }
    Sparse laplacian(nodes, nodes);
    laplacian.setFromTriplets(entries.begin(), entries.end());
    const auto plus = shiftedLogDetPlus(laplacian, {0.}, 1e-4, 1e-2);
    emit("chain.nodes", nodes);
    emit("chain.log_det_plus", plus.value);
    emit("chain.log_det_plus.error", plus.error);

    // As many Lanczos steps as there are eigenvalues make each probe of a
    // diagonal operator exact.
    const Vector diagonal =
        (Vector(6) << .4, .9, 1.3, 2.2, 3.1, 5.).finished();
    const auto trace = stochasticLogDet(
        [&](const Vector &v) { return Vector(diagonal.cwiseProduct(v)); }, 6, 4,
        6);
    emit("stochastic.diagonal", Matrix(diagonal));
    emit("stochastic.log_det", trace.value);
    emit("stochastic.standard_error", trace.standardError);
    return 0;
}
