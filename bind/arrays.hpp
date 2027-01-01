// SPDX-License-Identifier: MIT
#ifndef RGINSTANTON_BIND_ARRAYS_HPP_
#define RGINSTANTON_BIND_ARRAYS_HPP_
#include <cstddef>
#include <cstring>
#include <initializer_list>
#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <stdexcept>
#include <string>
#include <vector>

namespace nb = nanobind;
using Matrix = nb::ndarray<const double, nb::ndim<2>, nb::c_contig, nb::device::cpu>;
using Vector = nb::ndarray<const double, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
template <typename Array>
Array callback_array(nb::handle value, const char *name, std::initializer_list<std::size_t> shape) {
  Array array;
  if (!nb::try_cast(value, array, false)) {
    nb::ndarray<nb::ro, nb::device::cpu> source;
    const std::string label = std::string("surface callback ") + name;
    if (!nb::try_cast(value, source, false))
      throw std::invalid_argument(label + " must be a CPU array");
    using Code = nb::dlpack::dtype_code;
    const auto dtype = source.dtype();
    const auto code = static_cast<Code>(dtype.code);
    if (dtype.lanes != 1 || (code != Code::Int && code != Code::UInt && code != Code::Float &&
                             code != Code::Bfloat))
      throw std::invalid_argument(label + " must have a real numeric dtype");
    if (source.ndim() != shape.size())
      throw std::invalid_argument(label + " needs " + std::to_string(shape.size()) +
                                  " dimensions, received " + std::to_string(source.ndim()));
    if (!nb::try_cast(value, array))
      throw std::invalid_argument(label + " cannot be converted to contiguous CPU float64");
  }
  std::size_t axis = 0;
  for (const auto extent : shape) {
    if (array.shape(axis) != extent)
      throw std::invalid_argument(std::string("surface callback ") + name + " axis " +
                                  std::to_string(axis) + " needs length " + std::to_string(extent) +
                                  ", received " + std::to_string(array.shape(axis)));
    ++axis;
  }
  return array;
}

inline nb::ndarray<nb::numpy, double> copy_matrix(const std::vector<double> &values, std::size_t rows,
                                           std::size_t cols) {
  const std::size_t n = rows * cols == 0 ? 1 : rows * cols;
  auto *raw = new double[n];
  if (!values.empty() && rows * cols != 0) {
    std::memcpy(raw, values.data(), rows * cols * sizeof(double));
  }
  nb::capsule owner(raw, [](void *ptr) noexcept { delete[] static_cast<double *>(ptr); });
  const std::size_t shape[2] = {rows, cols};
  return nb::ndarray<nb::numpy, double>(raw, 2, shape, owner);
}

#endif
