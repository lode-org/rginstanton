// A Gaussian process on energies and gradients, the model of the searches that
// learn their surface. Two energies have the covariance
// s^2 exp(-|x - y|^2 / (2 l^2)), and a derivative has the derivative of it.
// The noise of a datum is given in units of its variance.
#pragma once
#include <Eigen/Cholesky>
#include <algorithm>
#include <cmath>
#include <functional>
#include <vector>

#include "gpr/quantum/PotentialPath.h"

struct Process {
    using V = Eigen::VectorXd;
    using M = Eigen::MatrixXd;
    using Points = std::vector<V>;
    using Values = std::vector<gpr::quantum::PotentialEvaluation>;

    double amplitude, length, noise;
    Points points{};
    V weights{};
    Points archive{};
    Values archived{};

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
    void refit(const Points &q, const Values &values)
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
        M k(n, n);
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
    Values evaluate(const Points &q) const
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
    std::function<bool(const V &, V &)> prepareHessian(const V &x) const
    {
        const auto d = x.size();
        const double square = length * length;
        M hessian = M::Zero(d, d);
        for (std::size_t j = 0; j < points.size(); ++j) {
            const auto at = static_cast<Eigen::Index>(j) * (d + 1);
            const V r = (x - points[j]) / square,
                    slope = weights.segment(at + 1, d);
            const double value = weights[at] + r.dot(slope);
            const M turned = r * slope.transpose() / square;
            hessian += covariance(x, 0, points[j], 0) *
                       (value * r * r.transpose() - turned -
                        turned.transpose() - value / square * M::Identity(d, d));
        }
        return [hessian](const V &direction, V &result) {
            result = hessian * direction;
            return true;
        };
    }

    // It has room for everything that was measured.
    void addObservations(const Points &q, const Values &values)
    {
        archive.insert(archive.end(), q.begin(), q.end());
        archived.insert(archived.end(), values.begin(), values.end());
    }
    void refitLocal(const Points &, const Values &, std::size_t)
    {
        refit(archive, archived);
    }
};
