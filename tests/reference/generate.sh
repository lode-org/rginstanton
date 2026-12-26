#!/bin/sh
# Rebuild the reference values from a GPRidge source tree:
#
#     tests/reference/generate.sh GPRIDGE_SOURCE EIGEN_INCLUDE [NAME...]
#
# Each NAME.cpp here is compiled with the GPRidge sources it uses and its
# output replaces NAME.txt. `gp` includes headers of the whole library and of
# its subprojects, which `meson subprojects download` puts into the tree.
set -eu
source=$1
eigen=$2
shift 2
here=$(cd "$(dirname "$0")" && pwd)
work=$(mktemp -d)
trap 'rm -r "$work"' EXIT
[ $# -gt 0 ] || set -- segments arcs determinants rates ring_rates bands paths geodesics gp

for name; do
    include="-I$source"
    case $name in
    segments)
        units="BoundedStationaryBath FrequencyFittedKinetic GaussianSegments
               GaussianTwistedRestriction GaussianTwistedTrace
               HarmonicReference" ;;
    arcs)
        units="ArcTailNewton ArcTailOptimizer FrequencyFittedKinetic
               GaussianSegments GaussianTwistedRestriction HarmonicReference" ;;
    rates)
        units="ConstrainedFamilyRate GaussianSegments
               GaussianTwistedRestriction GaussianTwistedTrace
               SaddleFamilyRate" ;;
    ring_rates)
        units="GaussianSegments GaussianTwistedRestriction" ;;
    paths)
        units="AmplitudeContinuation FrequencyFittedKinetic GaussianSegments
               HarmonicReference PotentialPath TwistedConstraintNewton" ;;
    geodesics)
        units="ZeroEnergyGeodesic" ;;
    baths)
        units= ;;
    gp)
        units=
        for headers in "$source"/subprojects/*/include; do
            include="$include -I$headers"
        done ;;
    *) units= ;;
    esac
    files=
    for unit in $units; do files="$files $source/gpr/quantum/$unit.cpp"; done
    # shellcheck disable=SC2086
    "${CXX:-g++}" -std=c++20 -O2 $include -isystem "$eigen" \
        "$here/$name.cpp" $files -o "$work/$name"
    "$work/$name" >"$work/$name.txt"
    mv "$work/$name.txt" "$here/$name.txt"
done
