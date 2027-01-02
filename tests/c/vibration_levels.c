/* Levels of vibrations through the C interface. */
#include "rginstanton.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CHECK(claim)                                                                     \
  do {                                                                                   \
    if (!(claim)) {                                                                      \
      fprintf(stderr, "line %d: %s (%s)\n", __LINE__, #claim, rginstanton_last_error()); \
      exit(1);                                                                           \
    }                                                                                    \
  } while (0)

static const double DEPTH = 10.0, MASS = 6.0;

static double morse(double x) { return DEPTH * pow(1.0 - exp(-x), 2.0); }

static double morse_level(int n) {
  const double quantum = sqrt(2.0 * DEPTH / MASS) * (n + 0.5);
  return quantum - quantum * quantum / (4.0 * DEPTH);
}

static rginstanton_status_t stretch(void *user, int64_t n_places, int64_t n_coordinates,
                                  const double *places, double *energies) {
  int64_t *calls = user;
  CHECK(n_coordinates == 1);
  for (int64_t i = 0; i < n_places; ++i) energies[i] = morse(places[i]);
  *calls += n_places;
  return RGINSTANTON_OK;
}

/* A bend in a plane with a stretch, w = 1 and 2. */
static rginstanton_status_t bend(void *user, int64_t n_places, int64_t n_coordinates,
                               const double *places, double *energies) {
  (void)user;
  CHECK(n_coordinates == 2);
  for (int64_t i = 0; i < n_places; ++i) {
    const double r = places[2 * i], x = places[2 * i + 1];
    energies[i] = 0.5 * r * r + 2.0 * x * x;
  }
  return RGINSTANTON_OK;
}

static rginstanton_status_t refuse(void *user, int64_t n_places, int64_t n_coordinates,
                                 const double *places, double *energies) {
  (void)user, (void)n_places, (void)n_coordinates, (void)places, (void)energies;
  return RGINSTANTON_SURFACE_FAILED;
}

static void levels_of_a_line(void) {
  const rginstanton_coordinate_t line = {RGINSTANTON_COORDINATE_LINE, -2.0, 12.0, MASS};
  int64_t calls = 0;
  rginstanton_vibration_t vibration = {
      .n_coordinates = 1, .coordinates = &line, .hbar = 1.0, .potential = stretch, .user = &calls};
  rginstanton_vibration_levels_t *found = NULL;
  CHECK(rginstanton_vibration_lowest(&vibration, 5, &found) == RGINSTANTON_OK);
  CHECK(rginstanton_vibration_levels_len(found) == 5);
  CHECK(rginstanton_vibration_levels_evaluations(found) == calls);
  rginstanton_vibration_level_t levels[5];
  CHECK(rginstanton_vibration_levels_copy(found, levels) == RGINSTANTON_OK);
  for (int n = 0; n < 5; ++n) {
    CHECK(fabs(levels[n].energy - morse_level(n)) <= levels[n].error);
    CHECK(levels[n].error < 1e-8 && levels[n].degeneracy == 1 && levels[n].momentum == 0);
  }
  double wave[5];
  CHECK(rginstanton_vibration_levels_waves(found, wave) == RGINSTANTON_INVALID_PARAMETER);
  CHECK(strstr(rginstanton_last_error(), "states"));
  rginstanton_vibration_levels_free(found);

  CHECK(rginstanton_vibration_below(&vibration, 0.5 * (morse_level(2) + morse_level(3)), &found) ==
        RGINSTANTON_OK);
  CHECK(rginstanton_vibration_levels_len(found) == 3);
  rginstanton_vibration_levels_free(found);

  double all = 0.0;
  for (int n = 0; n < 10; ++n) all += exp(-(morse_level(n) - morse_level(0)) / 0.3);
  rginstanton_log_partition_t sum;
  CHECK(rginstanton_vibration_log_partition(&vibration, 0.3, 1.0, &sum, NULL) == RGINSTANTON_OK);
  CHECK(fabs(sum.value - (log(all) - morse_level(0) / 0.3)) <= sum.error && sum.error < 1e-5);

  const rginstanton_coordinate_t narrow = {RGINSTANTON_COORDINATE_LINE, -2.0, 1.0, MASS};
  vibration.coordinates = &narrow;
  CHECK(rginstanton_vibration_lowest(&vibration, 5, &found) == RGINSTANTON_INVALID_PARAMETER);
  CHECK(found == NULL && strstr(rginstanton_last_error(), "upper end"));
  vibration.coordinates = &line;
  vibration.potential = refuse;
  CHECK(rginstanton_vibration_lowest(&vibration, 5, &found) == RGINSTANTON_SURFACE_FAILED);
  vibration.potential = NULL;
  CHECK(rginstanton_vibration_lowest(&vibration, 5, &found) == RGINSTANTON_NULL_SURFACE);
  CHECK(rginstanton_vibration_lowest(NULL, 5, &found) == RGINSTANTON_INVALID_PARAMETER);
  CHECK(rginstanton_vibration_lowest(&vibration, 5, NULL) == RGINSTANTON_NULL_REPORT);
  rginstanton_vibration_levels_free(NULL);
}

static void levels_of_a_bend_with_a_stretch(void) {
  const rginstanton_coordinate_t pair[2] = {{RGINSTANTON_COORDINATE_PLANE, 0.0, 8.0, 1.0},
                                          {RGINSTANTON_COORDINATE_LINE, -5.0, 5.0, 1.0}};
  const rginstanton_vibration_t vibration = {
      .n_coordinates = 2, .coordinates = pair, .hbar = 1.0, .potential = bend};
  rginstanton_vibration_levels_t *found = NULL;
  CHECK(rginstanton_vibration_lowest(&vibration, 3, &found) == RGINSTANTON_OK);
  CHECK(rginstanton_vibration_levels_len(found) == 2);
  rginstanton_vibration_level_t levels[2];
  int64_t counts[2];
  CHECK(rginstanton_vibration_levels_copy(found, levels) == RGINSTANTON_OK);
  CHECK(rginstanton_vibration_levels_counts(found, counts) == RGINSTANTON_OK);
  CHECK(counts[0] * counts[1] == rginstanton_vibration_levels_points(found));
  CHECK(fabs(levels[0].energy - 2.0) <= levels[0].error && levels[0].degeneracy == 1);
  CHECK(fabs(levels[1].energy - 3.0) <= levels[1].error && levels[1].degeneracy == 2);
  CHECK(levels[1].momentum == 1);
  rginstanton_vibration_levels_free(found);

  /* The mean of r^2 / 2 is half the energy of the bend. */
  rginstanton_log_partition_t sum;
  rginstanton_vibration_density_t *density = NULL;
  CHECK(rginstanton_vibration_log_partition(&vibration, 0.5, 1.0, &sum, &density) == RGINSTANTON_OK);
  const double exact = -2.0 * log(2.0 * sinh(1.0)) - log(2.0 * sinh(2.0));
  CHECK(fabs(sum.value - exact) <= sum.error);
  const size_t points = (size_t)rginstanton_vibration_density_points(density);
  double *values = malloc(points * sizeof *values), *weights = malloc(points * sizeof *weights);
  double *places = malloc(2 * points * sizeof *places);
  CHECK(values && weights && places);
  CHECK(rginstanton_vibration_density_copy(density, counts, values) == RGINSTANTON_OK);
  CHECK(rginstanton_vibration_grid(2, pair, counts, places, weights) == RGINSTANTON_OK);
  double whole = 0.0, mean = 0.0;
  for (size_t i = 0; i < points; ++i) {
    whole += weights[i] * values[i];
    mean += weights[i] * values[i] * 0.5 * places[2 * i] * places[2 * i];
  }
  CHECK(fabs(whole - 1.0) < 1e-9 && fabs(mean - 0.5 / tanh(1.0)) < 1e-5);
  free(values), free(weights), free(places);
  rginstanton_vibration_density_free(density);
}

static void states_of_values_on_a_grid(void) {
  enum { POINTS = 80, LEVELS = 3 };
  const rginstanton_coordinate_t line = {RGINSTANTON_COORDINATE_LINE, -9.0, 9.0, 1.0};
  const int64_t counts[1] = {POINTS};
  double x[POINTS], weights[POINTS], energies[POINTS], moved[POINTS];
  CHECK(rginstanton_vibration_grid(1, &line, counts, x, weights) == RGINSTANTON_OK);
  for (int i = 0; i < POINTS; ++i) {
    energies[i] = 0.5 * x[i] * x[i];
    moved[i] = 0.5 * (x[i] - 1.0) * (x[i] - 1.0);
  }
  rginstanton_vibration_options_t options;
  CHECK(rginstanton_vibration_options_default(&options) == RGINSTANTON_OK);
  CHECK(options.end_width == 0.05 && options.max_points == 65536 && options.states == 0);
  options.states = 1;
  rginstanton_vibration_t vibration = {.n_coordinates = 1, .coordinates = &line, .hbar = 1.0,
                                     .options = &options, .counts = counts, .energies = energies};
  rginstanton_vibration_levels_t *own = NULL, *other = NULL;
  CHECK(rginstanton_vibration_lowest(&vibration, LEVELS, &own) == RGINSTANTON_OK);
  vibration.energies = moved;
  CHECK(rginstanton_vibration_lowest(&vibration, LEVELS, &other) == RGINSTANTON_OK);
  double elements[LEVELS][LEVELS];
  CHECK(rginstanton_vibration_levels_elements(own, other, NULL, &elements[0][0]) == RGINSTANTON_OK);
  CHECK(fabs(fabs(elements[0][0]) - exp(-0.25)) < 1e-9);
  CHECK(rginstanton_vibration_levels_elements(own, own, x, &elements[0][0]) == RGINSTANTON_OK);
  CHECK(fabs(fabs(elements[0][1]) - sqrt(0.5)) < 1e-9 && fabs(elements[0][0]) < 1e-9);

  double waves[POINTS][LEVELS], norm = 0.0, at[1][LEVELS];
  CHECK(rginstanton_vibration_levels_waves(own, &waves[0][0]) == RGINSTANTON_OK);
  for (int i = 0; i < POINTS; ++i) norm += weights[i] * waves[i][1] * waves[i][1];
  CHECK(fabs(norm - 1.0) < 1e-12);
  const double place = 0.3;
  CHECK(rginstanton_vibration_levels_waves_at(own, 1, &place, &at[0][0]) == RGINSTANTON_OK);
  CHECK(fabs(fabs(at[0][0]) - pow(acos(-1.0), -0.25) * exp(-0.045)) < 1e-9);

  /* The kinetic energy of the lowest wave is a quarter, and so is that of its slope. */
  static double kinetic[POINTS][POINTS], slope[POINTS][POINTS];
  CHECK(rginstanton_vibration_kinetic(&line, POINTS, 0, 1.0, &kinetic[0][0]) == RGINSTANTON_OK);
  CHECK(rginstanton_vibration_derivative(&line, POINTS, &slope[0][0]) == RGINSTANTON_OK);
  double energy = 0.0, squared = 0.0;
  for (int i = 0; i < POINTS; ++i) {
    double rise = 0.0;
    for (int j = 0; j < POINTS; ++j) {
      energy += weights[i] * waves[i][0] * kinetic[i][j] * waves[j][0];
      rise += slope[i][j] * waves[j][0];
    }
    squared += 0.5 * weights[i] * rise * rise;
  }
  CHECK(fabs(energy - 0.25) < 1e-9 && fabs(squared - 0.25) < 1e-9);
  rginstanton_vibration_levels_free(own);
  rginstanton_vibration_levels_free(other);
}

int main(void) {
  levels_of_a_line();
  levels_of_a_bend_with_a_stretch();
  states_of_values_on_a_grid();
  puts("RGINSTANTON_VIBRATION_LEVELS_OK");
  return 0;
}
