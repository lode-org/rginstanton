// SPDX-License-Identifier: MIT
#include "arrays.hpp"
#include <cmath>
#include <cstdint>
#include <memory>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>
#include <optional>
#include <rgbind/rgbind.hpp>
#include <rginstanton.h>

namespace {
using Coordinate = rginstanton_coordinate_t;
using Level = rginstanton_vibration_level_t;
using Coordinates = std::vector<Coordinate>;
using Array = nb::ndarray<nb::numpy, double>;
using Counts = nb::ndarray<nb::numpy, std::int64_t>;

void check(rginstanton_status_t status) {
  if (status != RGINSTANTON_OK)
    throw std::runtime_error(std::string(rginstanton_status_name(status)) + ": " +
                             rginstanton_last_error());
}

template <typename T, typename Value>
nb::ndarray<nb::numpy, T> column(const std::vector<Level> &levels, Value Level::*of) {
  auto *raw = new T[levels.empty() ? 1 : levels.size()];
  for (std::size_t i = 0; i < levels.size(); ++i) raw[i] = levels[i].*of;
  nb::capsule owner(raw, [](void *ptr) noexcept { delete[] static_cast<T *>(ptr); });
  const std::size_t shape[1] = {levels.size()};
  return nb::ndarray<nb::numpy, T>(raw, 1, shape, owner);
}

Array vector_of(const std::vector<double> &values) {
  auto *raw = new double[values.empty() ? 1 : values.size()];
  std::copy(values.begin(), values.end(), raw);
  nb::capsule owner(raw, [](void *ptr) noexcept { delete[] static_cast<double *>(ptr); });
  const std::size_t shape[1] = {values.size()};
  return Array(raw, 1, shape, owner);
}

nb::tuple counts_of(const std::vector<std::int64_t> &counts) {
  nb::list all;
  for (const auto count : counts) all.append(count);
  return nb::tuple(all);
}

struct PotentialCallback {
  nb::callable *fn;
  rgbind::CallContext *ctx;
  std::string error;
};

extern "C" rginstanton_status_t python_potential(void *user, std::int64_t n_places,
                                               std::int64_t n_coordinates, const double *places,
                                               double *energies) {
  auto *state = static_cast<PotentialCallback *>(user);
  const auto rows = static_cast<std::size_t>(n_places);
  const auto columns = static_cast<std::size_t>(n_coordinates);
  try {
    nb::gil_scoped_acquire gil;
    if (!gil.is_valid()) return RGINSTANTON_SURFACE_FAILED;
    const std::vector<double> own(places, places + rows * columns);
    const nb::object result = (*state->fn)(copy_matrix(own, rows, columns));
    const auto found = callback_array<Vector>(result, "energy", {rows});
    std::memcpy(energies, found.data(), rows * sizeof(double));
    if (PyErr_CheckSignals() < 0) {
      nb::python_error err;
      state->ctx->capture(err);
      return RGINSTANTON_SURFACE_FAILED;
    }
    return RGINSTANTON_OK;
  } catch (nb::python_error &err) {
    state->ctx->capture(err);
    return RGINSTANTON_SURFACE_FAILED;
  } catch (const std::exception &err) {
    state->error = err.what();
    return RGINSTANTON_SURFACE_FAILED;
  }
}

/** Values that a caller leaves out keep the default of the library. */
struct OptionValues {
  std::optional<double> tolerance, end_width, end_error, end_weight;
  std::optional<std::int64_t> max_points, max_levels, dense_points;

  rginstanton_vibration_options_t resolved(bool states) const {
    rginstanton_vibration_options_t own{};
    check(rginstanton_vibration_options_default(&own));
    if (tolerance && !(*tolerance > 0.0)) throw nb::value_error("tolerance must be positive");
    own.tolerance = tolerance.value_or(own.tolerance);
    own.end_width = end_width.value_or(own.end_width);
    own.end_error = end_error.value_or(own.end_error);
    own.end_weight = end_weight.value_or(own.end_weight);
    own.max_points = max_points.value_or(own.max_points);
    own.max_levels = max_levels.value_or(own.max_levels);
    own.dense_points = dense_points.value_or(own.dense_points);
    own.states = states ? 1 : 0;
    return own;
  }
};

/** Calls `with` on the vibration without the interpreter lock. The potential is a function
 * of the places or the energies on a grid, whose shape gives the number of points. */
template <typename Call>
void with_vibration(nb::object potential, const Coordinates &coordinates, double hbar,
                    const rginstanton_vibration_options_t &options, Call with) {
  if (coordinates.empty() || coordinates.size() > 3)
    throw nb::value_error("a vibration needs one to three coordinates");
  rginstanton_vibration_t own{};
  own.n_coordinates = static_cast<std::int64_t>(coordinates.size());
  own.coordinates = coordinates.data();
  own.hbar = hbar;
  own.options = &options;
  rgbind::CallContext ctx;
  nb::callable fn;
  PotentialCallback state{&fn, &ctx, {}};
  std::vector<std::int64_t> counts;
  std::vector<double> energies;
  if (nb::isinstance<nb::callable>(potential)) {
    fn = nb::borrow<nb::callable>(potential);
    own.potential = python_potential;
    own.user = &state;
  } else {
    nb::ndarray<const double, nb::c_contig, nb::device::cpu> values;
    if (!nb::try_cast(potential, values))
      throw nb::type_error("potential must be a callable or an array of energies on a grid");
    if (values.ndim() != coordinates.size())
      throw nb::value_error(("the energies need one axis for each of " +
                             std::to_string(coordinates.size()) + " coordinates, received " +
                             std::to_string(values.ndim()))
                                .c_str());
    for (std::size_t axis = 0; axis < values.ndim(); ++axis)
      counts.push_back(static_cast<std::int64_t>(values.shape(axis)));
    energies.assign(values.data(), values.data() + values.size());
    own.counts = counts.data();
    own.energies = energies.data();
  }
  rginstanton_status_t status = RGINSTANTON_OK;
  {
    nb::gil_scoped_release release;
    status = with(own);
  }
  ctx.rethrow_if_set();
  if (!state.error.empty()) throw std::invalid_argument(state.error);
  check(status);
}

struct LevelsPy {
  std::shared_ptr<rginstanton_vibration_levels_t> own;
  std::vector<Level> levels;
  std::vector<std::int64_t> counts;
  bool states = false;

  std::size_t points() const {
    return static_cast<std::size_t>(rginstanton_vibration_levels_points(own.get()));
  }
};

LevelsPy vibration_levels(nb::object potential, const Coordinates &coordinates,
                          std::optional<std::int64_t> count, std::optional<double> below, double hbar,
                          bool states, std::optional<double> tolerance,
                          std::optional<double> end_width, std::optional<double> end_error,
                          std::optional<std::int64_t> max_points,
                          std::optional<std::int64_t> max_levels,
                          std::optional<std::int64_t> dense_points) {
  if (count.has_value() == below.has_value())
    throw nb::value_error("give either count or below");
  if (count && *count < 1) throw nb::value_error("count must be positive");
  const auto options = OptionValues{tolerance, end_width, end_error, {}, max_points, max_levels,
                                    dense_points}
                           .resolved(states);
  rginstanton_vibration_levels_t *raw = nullptr;
  with_vibration(potential, coordinates, hbar, options, [&](const rginstanton_vibration_t &own) {
    return count ? rginstanton_vibration_lowest(&own, *count, &raw)
                 : rginstanton_vibration_below(&own, *below, &raw);
  });
  LevelsPy found{{raw, rginstanton_vibration_levels_free}, {}, {}, states};
  found.levels.resize(static_cast<std::size_t>(rginstanton_vibration_levels_len(raw)));
  if (!found.levels.empty()) check(rginstanton_vibration_levels_copy(raw, found.levels.data()));
  found.counts.resize(coordinates.size());
  check(rginstanton_vibration_levels_counts(raw, found.counts.data()));
  return found;
}

std::optional<Array> waves(const LevelsPy &own) {
  if (!own.states) return std::nullopt;
  std::vector<double> values(own.points() * own.levels.size() + 1);
  check(rginstanton_vibration_levels_waves(own.own.get(), values.data()));
  return copy_matrix(values, own.points(), own.levels.size());
}

Array waves_at(const LevelsPy &own, Matrix places) {
  if (places.shape(1) != own.counts.size())
    throw nb::value_error("places must be shaped (n_places, n_coordinates)");
  std::vector<double> values(places.shape(0) * own.levels.size() + 1);
  check(rginstanton_vibration_levels_waves_at(own.own.get(), static_cast<std::int64_t>(places.shape(0)),
                                            places.data(), values.data()));
  return copy_matrix(values, places.shape(0), own.levels.size());
}

Array elements(const LevelsPy &own, const LevelsPy &other, std::optional<Vector> diagonal) {
  if (diagonal && diagonal->shape(0) != own.points())
    throw nb::value_error(("diagonal needs a value for each of " + std::to_string(own.points()) +
                           " points, received " + std::to_string(diagonal->shape(0)))
                              .c_str());
  std::vector<double> values(own.levels.size() * other.levels.size() + 1);
  check(rginstanton_vibration_levels_elements(own.own.get(), other.own.get(),
                                            diagonal ? diagonal->data() : nullptr, values.data()));
  return copy_matrix(values, own.levels.size(), other.levels.size());
}

struct LogPartitionPy {
  rginstanton_log_partition_t own{};
  std::vector<double> density;
  std::vector<std::int64_t> counts;
};

LogPartitionPy log_partition(nb::object potential, const Coordinates &coordinates, double temperature,
                             double boltzmann, double hbar, bool density,
                             std::optional<double> tolerance, std::optional<double> end_width,
                             std::optional<double> end_error, std::optional<double> end_weight,
                             std::optional<std::int64_t> max_points,
                             std::optional<std::int64_t> max_levels,
                             std::optional<std::int64_t> dense_points) {
  const auto options = OptionValues{tolerance,  end_width,  end_error,   end_weight,
                                    max_points, max_levels, dense_points}
                           .resolved(density);
  LogPartitionPy found;
  rginstanton_vibration_density_t *raw = nullptr;
  with_vibration(potential, coordinates, hbar, options, [&](const rginstanton_vibration_t &own) {
    return rginstanton_vibration_log_partition(&own, temperature, boltzmann, &found.own,
                                             density ? &raw : nullptr);
  });
  if (raw != nullptr) {
    const std::unique_ptr<rginstanton_vibration_density_t, decltype(&rginstanton_vibration_density_free)>
        owner(raw, rginstanton_vibration_density_free);
    found.density.resize(static_cast<std::size_t>(rginstanton_vibration_density_points(raw)));
    found.counts.resize(coordinates.size());
    check(rginstanton_vibration_density_copy(raw, found.counts.data(), found.density.data()));
  }
  return found;
}

nb::tuple grid(const Coordinates &coordinates, const std::vector<std::int64_t> &counts) {
  if (coordinates.empty() || coordinates.size() > 3 || coordinates.size() != counts.size())
    throw nb::value_error("a grid needs one to three coordinates, each with a number of points");
  std::size_t points = 1;
  for (const auto count : counts) {
    if (count < 2) throw nb::value_error("each coordinate needs at least two points");
    if (static_cast<std::size_t>(count) > (std::size_t{1} << 28) / points)
      throw nb::value_error("the grid has too many points");
    points *= static_cast<std::size_t>(count);
  }
  std::vector<double> places(points * coordinates.size()), weights(points);
  check(rginstanton_vibration_grid(static_cast<std::int64_t>(coordinates.size()), coordinates.data(),
                                 counts.data(), places.data(), weights.data()));
  return nb::make_tuple(copy_matrix(places, points, coordinates.size()), vector_of(weights));
}

template <typename Call> Array matrix(std::int64_t count, Call fill) {
  if (count < 2 || count > (std::int64_t{1} << 14))
    throw nb::value_error("count must be from 2 to 16384");
  const auto side = static_cast<std::size_t>(count);
  std::vector<double> values(side * side);
  check(fill(values.data()));
  return copy_matrix(values, side, side);
}

std::string described(const Coordinate &own) {
  const auto number = [](double value) { return nb::cast<std::string>(nb::repr(nb::float_(value))); };
  if (own.kind == RGINSTANTON_COORDINATE_PLANE)
    return "Coordinate.plane(" + number(own.to) + ", " + number(own.mass) + ")";
  const std::string kind = own.kind == RGINSTANTON_COORDINATE_LINE ? "line" : "periodic";
  return "Coordinate." + kind + "(" + number(own.from) + ", " + number(own.to) + ", " +
         number(own.mass) + ")";
}
} // namespace

void bind_vibration(nb::module_ &m) {
  nb::class_<Coordinate>(m, "Coordinate", "One coordinate of a vibration with its mass.")
      .def_static(
          "line",
          [](double start, double end, double mass) {
            return Coordinate{RGINSTANTON_COORDINATE_LINE, start, end, mass};
          },
          nb::arg("start"), nb::arg("end"), nb::arg("mass"),
          "A coordinate from start to end, where the waves have to be small.")
      .def_static(
          "periodic",
          [](double start, double end, double mass) {
            return Coordinate{RGINSTANTON_COORDINATE_PERIODIC, start, end, mass};
          },
          nb::arg("start"), nb::arg("end"), nb::arg("mass"),
          "A coordinate whose end is its start again. The mass of an angle is its moment of inertia.")
      .def_static(
          "plane",
          [](double radius, double mass) {
            return Coordinate{RGINSTANTON_COORDINATE_PLANE, 0.0, radius, mass};
          },
          nb::arg("radius"), nb::arg("mass"),
          "The distance from the origin of a plane, for a bend in two directions. The potential depends "
          "on this distance only.")
      .def_ro("start", &Coordinate::from)
      .def_ro("end", &Coordinate::to, "The upper end, or the radius of a plane.")
      .def_ro("mass", &Coordinate::mass)
      .def("__repr__", described);

  nb::class_<LevelsPy>(m, "VibrationLevels", "Levels in ascending order.")
      .def("__len__", [](const LevelsPy &own) { return own.levels.size(); })
      .def_prop_ro("energies", [](const LevelsPy &own) { return column<double>(own.levels, &Level::energy); },
                   nb::rv_policy::move, "Energies on the scale of the potential.")
      .def_prop_ro("errors", [](const LevelsPy &own) { return column<double>(own.levels, &Level::error); },
                   nb::rv_policy::move, "Estimated error of each energy.")
      .def_prop_ro("range_errors",
                   [](const LevelsPy &own) { return column<double>(own.levels, &Level::range_error); },
                   nb::rv_policy::move, "Part of each error from the ends of the range.")
      .def_prop_ro("momenta",
                   [](const LevelsPy &own) { return column<std::int64_t>(own.levels, &Level::momentum); },
                   nb::rv_policy::move, "Angular momentum of each level in the plane, or zero.")
      .def_prop_ro("degeneracies",
                   [](const LevelsPy &own) { return column<std::int64_t>(own.levels, &Level::degeneracy); },
                   nb::rv_policy::move, "Two for a momentum above zero, and one otherwise.")
      .def_prop_ro("counts", [](const LevelsPy &own) { return counts_of(own.counts); },
                   nb::sig("def counts(self) -> tuple[int, ...]"),
                   "Number of points of each coordinate of the last grid.")
      .def_prop_ro("evaluations",
                   [](const LevelsPy &own) { return rginstanton_vibration_levels_evaluations(own.own.get()); },
                   "Places where the potential was taken.")
      .def_prop_ro("waves", waves, nb::rv_policy::move,
                   "Waves at the points of vibration_grid(coordinates, counts), a row for each point and a "
                   "column for each level, or None without states=True. The sum of the squares times the "
                   "weights is one.")
      .def("waves_at", waves_at, nb::arg("places"),
           "The waves at other places, shaped (n_places, n_coordinates). It needs states=True.")
      .def("elements", elements, nb::arg("other"), nb::arg("diagonal") = nb::none(),
           "Elements <i|D|j> with the other levels in the columns. diagonal is D at each point, and "
           "without it they are the overlaps. Both need states=True and one grid, which an array of "
           "energies gives them.");

  nb::class_<LogPartitionPy>(m, "LogPartition", "Partition function of all levels at a temperature.")
      .def_prop_ro("value", [](const LogPartitionPy &own) { return own.own.value; },
                   "ln Q with the energies on the scale of the potential.")
      .def_prop_ro("error", [](const LogPartitionPy &own) { return own.own.error; }, "Estimated error of ln Q.")
      .def_prop_ro("ground", [](const LogPartitionPy &own) { return own.own.ground.energy; }, "Lowest level.")
      .def_prop_ro("ground_error", [](const LogPartitionPy &own) { return own.own.ground.error; })
      .def_prop_ro("states", [](const LogPartitionPy &own) { return own.own.states; },
                   "Number of states in the sum.")
      .def_prop_ro("end_weight", [](const LogPartitionPy &own) { return own.own.end_weight; },
                   "Part of Q from levels at an end of the range. The error has it.")
      .def_prop_ro("evaluations", [](const LogPartitionPy &own) { return own.own.evaluations; },
                   "Places where the potential was taken.")
      .def_prop_ro("density",
                   [](const LogPartitionPy &own) -> std::optional<Array> {
                     if (own.density.empty()) return std::nullopt;
                     return vector_of(own.density);
                   },
                   nb::rv_policy::move,
                   "Probability of each point of vibration_grid(coordinates, counts) over its weight, or "
                   "None without density=True.")
      .def_prop_ro("counts",
                   [](const LogPartitionPy &own) -> nb::object {
                     if (own.counts.empty()) return nb::none();
                     return counts_of(own.counts);
                   },
                   nb::sig("def counts(self) -> tuple[int, ...] | None"),
                   "Number of points of each coordinate of the grid of density, or None.");

#define RGINSTANTON_POTENTIAL                                                                      \
  "potential: collections.abc.Callable[[numpy.typing.NDArray[numpy.float64]], "                  \
  "numpy.typing.NDArray[numpy.float64]] | numpy.typing.NDArray[numpy.float64], "                 \
  "coordinates: collections.abc.Sequence[Coordinate], "

  m.def("vibration_levels", &vibration_levels, nb::arg("potential"), nb::arg("coordinates"),
        nb::arg("count") = nb::none(), nb::kw_only(), nb::arg("below") = nb::none(), nb::arg("hbar") = 1.0,
        nb::arg("states") = false, nb::arg("tolerance") = nb::none(), nb::arg("end_width") = nb::none(),
        nb::arg("end_error") = nb::none(), nb::arg("max_points") = nb::none(),
        nb::arg("max_levels") = nb::none(), nb::arg("dense_points") = nb::none(),
        nb::sig("def vibration_levels(" RGINSTANTON_POTENTIAL
                "count: int | None = None, *, below: float | None = None, hbar: float = 1.0, "
                "states: bool = False, tolerance: float | None = None, end_width: float | None = None, "
                "end_error: float | None = None, max_points: int | None = None, "
                "max_levels: int | None = None, dense_points: int | None = None) -> VibrationLevels"),
        "Levels of an anharmonic vibration in one to three coordinates: those of the lowest count states, "
        "or all below an energy. potential(places) receives (n_places, n_coordinates) and returns the "
        "energy of each place, where infinity is a wall. An array has the energies at the points of "
        "vibration_grid(coordinates, potential.shape). Units are the caller's, with hbar in them. Each "
        "level has an error from finer grids and from ends that come inwards. A level that the ends "
        "change by more than end_error (1e-4) of its height raises RuntimeError with the name of the end. "
        "end_width (0.05) is the part of the range that comes off for this, once and twice, and then smaller "
        "parts at one end after the other where this says too little. The grid "
        "grows until each error is within tolerance (1e-9 of the height of the level) or it has "
        "max_points (65536). A request for more than max_levels (5000) levels is refused. A grid of more "
        "than dense_points (800) has its levels from Lanczos vectors.");

  m.def("log_partition", &log_partition, nb::arg("potential"), nb::arg("coordinates"),
        nb::arg("temperature"), nb::arg("boltzmann") = 1.0, nb::kw_only(), nb::arg("hbar") = 1.0,
        nb::arg("density") = false, nb::arg("tolerance") = nb::none(), nb::arg("end_width") = nb::none(),
        nb::arg("end_error") = nb::none(), nb::arg("end_weight") = nb::none(),
        nb::arg("max_points") = nb::none(), nb::arg("max_levels") = nb::none(),
        nb::arg("dense_points") = nb::none(),
        nb::sig("def log_partition(" RGINSTANTON_POTENTIAL
                "temperature: float, boltzmann: float = 1.0, *, hbar: float = 1.0, density: bool = False, "
                "tolerance: float | None = None, end_width: float | None = None, "
                "end_error: float | None = None, end_weight: float | None = None, "
                "max_points: int | None = None, max_levels: int | None = None, "
                "dense_points: int | None = None) -> LogPartition"),
        "ln Q of all levels of a vibration at a temperature, with its error. The error has the errors of "
        "the levels, those at an end of the range and all above the last one. tolerance (1e-6) counts in "
        "ln Q. More than end_weight (0.01) of Q from levels at an end raises RuntimeError. The other "
        "arguments are those of vibration_levels.");
#undef RGINSTANTON_POTENTIAL

  m.def("vibration_grid", &grid, nb::arg("coordinates"), nb::arg("counts"),
        nb::sig("def vibration_grid(coordinates: collections.abc.Sequence[Coordinate], counts: "
                "collections.abc.Sequence[int]) -> tuple[numpy.typing.NDArray[numpy.float64], "
                "numpy.typing.NDArray[numpy.float64]]"),
        "Points (n_points, n_coordinates) of a product grid with the last coordinate fastest, and their "
        "weights in an integral. A plane has the weight r dr.");
  m.def(
      "vibration_kinetic",
      [](const Coordinate &coordinate, std::int64_t count, std::int64_t momentum, double hbar) {
        return matrix(count, [&](double *out) {
          return rginstanton_vibration_kinetic(&coordinate, count, momentum, hbar, out);
        });
      },
      nb::arg("coordinate"), nb::arg("count"), nb::arg("momentum") = 0, nb::arg("hbar") = 1.0,
      "Kinetic energy between the points of one coordinate. It acts on a wave times the roots of the "
      "weights. momentum counts in a plane only.");
  m.def(
      "vibration_derivative",
      [](const Coordinate &coordinate, std::int64_t count) {
        return matrix(count, [&](double *out) {
          return rginstanton_vibration_derivative(&coordinate, count, out);
        });
      },
      nb::arg("coordinate"), nb::arg("count"),
      "First derivative between the points of a line or a period.");
}
