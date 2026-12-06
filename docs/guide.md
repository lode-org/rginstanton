# Obtain the source

To run LI-NEB with an atomistic potential and a CON seed band, follow the [eOn Morse barrier tutorial](https://eondocs.org/versions/v3.7.1/user_guide/lineb.html#run-a-morse-barrier-example). The example below uses the standalone solver on a barrier with an analytic action.

For the eOn example, the CPython 3.12 wheel on x86-64 Linux includes both the client and the instanton library. On a system with glibc 2.28 or newer, install it in a Python 3.12 environment.

```sh
python -m pip install --only-binary=eon-akmc 'eon-akmc==3.7.1'
```

The release tag fixes the solver, bindings, and documentation to the same source revision.
Record the commit used for each calculation alongside its settings and input geometry.

```bash
git clone --branch v0.1.2 --depth 1 https://github.com/lode-org/rginstanton.git
cd rginstanton
git rev-parse HEAD
```

# Build the Rust example

From the source checkout, use a Rust toolchain supporting edition 2024 and Rust 1.88 or later. The lockfile records the numerical dependencies used in the examples.

``` bash
cargo run --locked --release --example eckart
```

The example sets the target energy to 0.25 on the one-dimensional barrier $V(x)=\mathrm{sech}^2(x)$. Its two turning coordinates are $\pm\mathrm{acosh}(2)$. It constructs nine trial images, relaxes their mass-weighted path and reports the action, temperature and phase counters. The units in this example are reduced. When integrating a physical PES, supply consistent masses, coordinates, energies, Planck's constant and Boltzmann's constant.

For this barrier the analytic action is $\pi/\sqrt{2}$ (about 2.22144) and the temperature is $1/(2\pi\sqrt{2})$ (about 0.11254). The reported values approach these limits as the numerical tolerances and quadrature are refined.

To use the released Rust library in your own project, run `cargo add rginstanton@=0.1.2` in the directory containing your Cargo manifest. Implement `PointSurface::eval` with the potential energy and gradient at the supplied coordinates. See [the complete Rust example](../examples/eckart.rs).

# Install the C library and Python bindings with Pixi

The rg-forge channel provides the native library, C header and Python bindings for Linux and macOS on x86-64 and ARM64. To install the 0.1.0 release in its own environment, run:

```sh
pixi init --channel https://prefix.dev/rg-forge --channel conda-forge instanton-env
cd instanton-env
pixi add 'python=3.12' 'rginstanton=0.1.0' 'librginstanton=0.1.0'
pixi run python -c "from importlib.metadata import version; import rginstanton; print(version('rginstanton'))"
```

The version check prints 0.1.0. Keep `pixi.lock` with the calculation inputs to record the resolved packages.

# Install the C ABI

The `capi` feature exports the native library. The cargo-c installer places the shared library, `rginstanton.h` and pkg-config metadata beneath the chosen prefix. Building cargo-c 0.10.23 from source requires Rust 1.94 or later.

``` bash
cargo install cargo-c --version "=0.10.23" --locked
prefix="$PWD/target/c-prefix"
cargo cinstall --locked --release --features capi --prefix="$prefix" --libdir="$prefix/lib"
export PKG_CONFIG_PATH="$prefix/lib/pkgconfig:${PKG_CONFIG_PATH:-}"
cc -std=c11 tests/c/lineb_abi.c -o target/lineb-abi \
   $(pkg-config --cflags --libs rginstanton) -Wl,-rpath,"$prefix/lib" -lm
target/lineb-abi
```

The consumer evaluates an analytic barrier, runs the counted solve and checks the eight-image rate orbit. It checks the callback count against the library's counters and validates the finite-bead residual using the returned Cartesian gradients. Call `rginstanton_abi_version()` to read the linked library's ABI major (upper 16 bits) and minor (lower 16 bits).

# Install the Python bindings

The 0.1.2 distribution builds CPython 3.12 wheels for Linux x86-64 (glibc 2.28 or later), macOS 26 or later on Apple silicon, and 64-bit x86 Windows. Use the wheel in a clean environment and run the example from the tagged checkout above:

``` bash
uv venv --python 3.12 .venv
uv pip install --python .venv --only-binary=:all: rginstanton==0.1.2
uv run --no-project --python .venv examples/eckart.py
```

To build from the tagged checkout, use Python 3.10 or later with its development headers, a C++ compiler, CMake 3.22 or later and Rust 1.88 or later. On Ubuntu, `python3-dev` provides the headers for the system Python. For a different interpreter, install its matching development package. CMake needs the `Development.Module` component to compile the extension. The Python build backend installs nanobind.

From the checkout on Linux or macOS, use the standard library to create an environment and build the binding with pip:

``` bash
python3 -m venv .venv
.venv/bin/python -m pip install .
.venv/bin/python examples/eckart.py
```

The Python example passes nine Cartesian coordinates with two zeros per image for the transverse directions. Its NumPy callback supports a batch of images. The result contains the optimized path and temperature. `surface_calls["total"]` counts evaluated geometries even when the native solver requests several in one callback.

With the inputs above, the Python example prints the following action and temperature in reduced units.

```text
Action 2.221443, temperature 0.112539
```

The following line breaks the surface requests down by phase. This example requests a path with zero rate beads, so its rate phase has zero calls.

# Connect a native potential

The Python rgpot adapter takes an ASE prototype and an existing `RgpotCalculator`. It evaluates energy and forces together and returns the negative of the forces as the variational gradient. For a cache-capable potential the callback evaluates every image on the supplied native handle, using rgpot's ASE geometry preparation and cell normalization. Duplicate images count as separate requests. With a fresh store two identical images produce one computed result and one served result. Reopening that store serves both. Other potentials use `calculate_many`.

``` bash
uv pip install --python .venv/bin/python '.[rgpot]'
.venv/bin/python examples/rgpot_surface.py
```

With a cache-enabled rgpot Python build, attach its persistent result store to the potential. Here `atoms` and `coordinates` come from the dimer example.

``` python
from rgpot import LJPot, PotentialCache
from rgpot.ase import RgpotCalculator
from rginstanton.rgpot import rgpot_surface

potential = LJPot()
surface = rgpot_surface(atoms, RgpotCalculator(potential))
cache = PotentialCache("lineb-results.db")
potential.set_cache(cache)
energies, gradients = surface(coordinates)
computed, served = cache.counts()
```

The example evaluates two different argon dimer separations with rgpot's Lennard-Jones calculator. Use the returned callback as `surface` in `lineb_solve(..., batch_surface=True)` to evaluate a path.

Rust callers can enable the `rgpot` Cargo feature and pass a configured `rgpot_core::engine::EnginePotential` to `RgpotSurface::new`. Its cell and atomic numbers are constant throughout a solve. The following example uses the rgpot classical engine built with the Meson option `-Dwith_cache=true`. The `ljcluster` builtin evaluates the argon dimer with an all-pairs kernel. The periodic `lj` builtin also requires a compatible linkcell shared library beside librgpot or in `RGPOT_LINKCELL_LIBRARY`. Set `RGPOT_SOURCE` to the rgpot source tree and `RGPOT_CLASSICAL_ENGINE` to the plugin file. The following commands encode the builtin potential and use a local cache:

``` bash
RGPOT_LJ_PARAMS=lj.params
RGPOT_CACHE=lj.cache
printf '%s\n' '(name = "ljcluster")' | capnp encode \
    "$RGPOT_SOURCE/rgpot-core/schema/Potentials.capnp" BuiltinParams > "$RGPOT_LJ_PARAMS"
cargo run --locked --release --features rgpot --example rgpot_surface -- \
    "$RGPOT_CLASSICAL_ENGINE" "$RGPOT_LJ_PARAMS" "$RGPOT_CACHE"
```

It evaluates one geometry twice. A fresh cache on an engine that supports native caching reports one computed and one served result. Take counter differences on the same engine handle to isolate the cost of successive solves.

# Use a typed configuration profile

The optional Python integration uses rgconf to validate the INI and resolve aliases, units and profile defaults. For direct and GPRidge searches, install the Python binding from the rgconf 0.2.0 release:

``` sh
uv pip install --python .venv/bin/python --only-binary=:all: 'rgconf==0.2.0'
```

Supply the band coordinates in the same atom order as the callback and masses. For a path-only atomistic calculation:

``` python
from rginstanton import lineb_solve_from_ini

settings = """[Main]
job = lineb
[Lineb]
energy = 0.25
beads = 0
"""
path = lineb_solve_from_ini(eckart, images, np.ones(1), settings)
print(path.temperature, path.surface_calls)
```

Here `eckart`, `images` and `np` come from the Python barrier example. The `eonLegacyIni` profile supplies its ħ and Boltzmann constant for energies in eV, lengths in Å and masses in amu. A direct `lineb_solve` call uses its explicit numerical constants and supports reduced units. A molecular calculation can select adjacent-image fits with `adjacent_alignment=True`. Molecular alignment requires a molecular mass mode. A configured zero `endpoint_kappa` or `image_hessian_step` selects the solver default. With zero beads the solve measures the optimized path and leaves the rate unavailable. The callback receives no rate geometries. A nonempty `result_cache` is passed to the provider through the caller's `configure_cache(path)` function.

# Fit an LI band proposal with GPRidge

Install the GPRidge C library, headers and pkg-config file. Build the optional path search and run the paired C example against a radial barrier with a fixed reference atom. The `mobile` argument gives the second atom a finite mass and runs the same comparison with two mobile atoms.

``` bash
cargo build --locked --release --features capi,gpridge
cc -std=c11 -Iinclude examples/gpridge_search.c -Ltarget/release -lrginstanton -lm -o target/gpridge_search
LD_LIBRARY_PATH="$PWD/target/release:$LD_LIBRARY_PATH" target/gpridge_search
LD_LIBRARY_PATH="$PWD/target/release:$LD_LIBRARY_PATH" target/gpridge_search mobile
```

For a source installation without pkg-config, set `GPRIDGE_INCLUDE_DIR` to the directory containing `gpr/capi/gpridge_c.h` and `GPRIDGE_LIB_DIR` to the directory containing libgpridge. A Python source wheel enables the same backend with `pip install . -Ccmake.define.RGINSTANTON_GPRIDGE=ON`.

rgconf 0.2.0 exposes the GPRidge search settings through `resolve_lineb_ini_fields`. Use `search_model = gpridge` in the rgconf `[Lineb]` section. Pass the mobile atomic numbers and any fixed atoms and their coordinates to the configured solver. Fixed reference atoms provide pair descriptors in an external field. A single free atom has no internal distances. The fixed-atom case requires a GPRidge atomic model that activates the supplied reference neighbors.

Set `[band] max_inner_iter` to limit model-based optimizer steps. Its canonical key is `gpridge.bandExtensions.maxInnerIterations`. A limit of zero leaves the physical optimization unchanged and makes no training acquisitions. The separate `surrogateGp.maxIterations` limits the GPRidge hyperparameter fit.

The solver obtains energies and Cartesian gradients at the prepared physical seed, trains one GPRidge model, and optimizes a candidate on its predictions. The total proposal displacement obeys the mass-weighted `max_move` limit per atom for molecular coordinates and over the whole band for coordinate masses. Zero leaves the displacement uncapped. Both bands use the momentum regularization width set by the physical input seed throughout the solve. A candidate becomes the starting band for physical optimization only if its measured maximum force relative to the stopping tolerances improves and its interior images satisfy the fixed-energy constraint. All terminal convergence, clock, orbit and curvature evaluations use the physical provider. `LinebResult.search_counts` reports training and audit rows, model fits and predictions, trial iterations and accepted bands. Training acquisitions and audits also count toward the physical optimizer phase. Compare the observed physical totals for the particular problem.
