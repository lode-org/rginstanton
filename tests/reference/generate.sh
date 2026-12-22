#!/bin/sh
# Rebuild the reference values from a GPRidge source tree:
#
#     tests/reference/generate.sh GPRIDGE_SOURCE EIGEN_INCLUDE [NAME...]
#
# Each NAME.cpp here is compiled with the GPRidge sources it uses and its
# output replaces NAME.txt.
set -eu
source=$1
eigen=$2
shift 2
here=$(cd "$(dirname "$0")" && pwd)
work=$(mktemp -d)
trap 'rm -r "$work"' EXIT
[ $# -gt 0 ] || set -- segments arcs determinants rates bands paths

for name; do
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
    paths)
        units="AmplitudeContinuation FrequencyFittedKinetic GaussianSegments
               HarmonicReference PotentialPath TwistedConstraintNewton" ;;
    *) units= ;;
    esac
    files=
    for unit in $units; do files="$files $source/gpr/quantum/$unit.cpp"; done
    # shellcheck disable=SC2086
    "${CXX:-g++}" -std=c++20 -O2 -I"$source" -isystem "$eigen" \
        "$here/$name.cpp" $files -o "$work/$name"
    "$work/$name" >"$work/$name.txt"
    mv "$work/$name.txt" "$here/$name.txt"
done
