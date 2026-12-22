// Reference values as text: one matrix per line, written as its key, the
// number of rows, the number of columns and then the entries row by row.
// Seventeen significant digits restore every double exactly.
#pragma once
#include <Eigen/Core>
#include <cstdio>
#include <string>
#include <vector>

inline void emit(const std::string &key, const Eigen::MatrixXd &value)
{
    std::printf("%s %td %td", key.c_str(), value.rows(), value.cols());
    for (Eigen::Index i = 0; i < value.rows(); ++i)
        for (Eigen::Index j = 0; j < value.cols(); ++j)
            std::printf(" %.17g", value(i, j));
    std::printf("\n");
}

inline void emit(const std::string &key, double value)
{
    emit(key, Eigen::MatrixXd(Eigen::MatrixXd::Constant(1, 1, value)));
}

// A list of equally long vectors, one per row.
inline void emit(const std::string &key,
                 const std::vector<Eigen::VectorXd> &rows)
{
    Eigen::MatrixXd value(static_cast<Eigen::Index>(rows.size()),
                          rows.empty() ? 0 : rows.front().size());
    for (Eigen::Index i = 0; i < value.rows(); ++i)
        value.row(i) = rows[static_cast<std::size_t>(i)].transpose();
    emit(key, value);
}

inline void emit(const std::string &key, const std::vector<double> &values)
{
    emit(key, Eigen::MatrixXd(Eigen::Map<const Eigen::VectorXd>(
                  values.data(), static_cast<Eigen::Index>(values.size()))));
}
