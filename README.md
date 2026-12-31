<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/source/_static/logo-dark.svg">
  <img alt="rginstanton" src="docs/source/_static/logo-light.svg" width="288" height="72">
</picture>

# rginstanton

rginstanton computes tunneling paths and harmonic quantum transition-state rates. At a fixed energy it uses the line-integral nudged elastic band (LI-NEB), from Rust, C and Python. At a fixed temperature it uses ring polymers and arcs with harmonic tails, from Rust.

Install the released library from [crates.io](https://crates.io/crates/rginstanton) or [PyPI](https://pypi.org/project/rginstanton/). The [solver guide](https://rginstanton.rgoswami.me/guide.html) includes a worked Eckart barrier. The [eOn tutorial](https://eondocs.org/tutorials/lineb.html) runs a Morse barrier with a CON seed band.

The [getting started guide](https://rginstanton.rgoswami.me/guide.html) ([Org source](docs/orgmode/guide.org)) builds a Rust example, a native C consumer and the Python bindings. The [API reference](https://rginstanton.rgoswami.me/reference.html) ([Org source](docs/orgmode/reference.org)) describes callback shapes, units, phase counts and rate observations. The [LI-NEB tutorial](https://rginstanton.rgoswami.me/lineb.html) ([Org source](docs/orgmode/lineb.org)) covers fixed-energy optimization. The [GPRidge active-learning tutorial](https://rginstanton.rgoswami.me/gpridge-active.html) ([Org source](docs/orgmode/gpridge-active.org)) covers multi-pass surrogate LI-NEB, decoupled support-subset Hessian rates (`lineb_rate_from_hessians`), and off-stationary molecular Ward rigid-column Hessian completion (`hqtst_rate_ward_interpolated_hessian_supports`, `ward_cartesian_hessian`). The [Goswami factor guide](https://rginstanton.rgoswami.me/goswami.html) ([Org source](docs/orgmode/goswami.org)) covers turning-point quadrature and thermal flux integration. The [Host-stepped LI-NEB](https://rginstanton.rgoswami.me/line-neb.html) ([Org source](docs/orgmode/line-neb.org)) page seeds a band from a saddle, steps it from Rust and integrates along the converged path. The [Instantons at a fixed temperature](https://rginstanton.rgoswami.me/thermal.html) ([Org source](docs/orgmode/thermal.org)) page finds closed paths, computes their rate and saves evaluations with a model. [A geodesic start](https://rginstanton.rgoswami.me/geodesic.html) ([Org source](docs/orgmode/geodesic.org)) builds the first path of that search from a minimum, a saddle and a period. [Levels of anharmonic vibrations](https://rginstanton.rgoswami.me/vibration.html) ([Org source](docs/orgmode/vibration.org)) gives the energy levels and the partition function of a stretch, a bend, a turn or a product of them. [Theory and comparison](https://rginstanton.rgoswami.me/theory.html) ([Org source](docs/orgmode/theory.org)) derives the rate and compares it with ring-polymer instanton codes.

To build the HTML manual from its Org sources, run `pixi run -e docs docbld` and open `docs/build/index.html`. The manual displays the package version of the checkout.

The solver accepts energy and gradient callbacks. The optional `rgpot` Cargo feature connects a native rgpot engine and its persistent result cache to the same solver. An eOn client can link the native library independently.

The extraction source is the registry archive `rgsaddle-0.8.0.crate`, SHA-256 `779b28b7d0e502314eebc67269a2d2b6af607dc751c06867cd11b9a6ffc61e8f`. See [LICENSE](LICENSE) and [third-party notices](LICENSES/NOTICE.txt).

## Publishing a release

The [release guide](https://github.com/stackhands/.github/blob/main/RELEASING.md) that all sister projects share describes how a version is prepared and tagged. Pushing the tag runs the workflow `release`:

- It checks that the tag names the version in `Cargo.toml`, `pyproject.toml` and `CITATION.cff`.
- It builds the source distribution, builds the wheels from it, and tests each of them. It uploads them to PyPI from the environment `pypi` and fails unless PyPI has every file with the digest of this run.
- It uploads the crate to crates.io from the environment `crates-io`, without waiting for the wheels, and compares the digest in the same way.
- It publishes the tag on GitHub with the distributions, a bill of materials, checksums and signed statements about where they come from.

Run the workflow by hand on a branch to build and test the distributions. Such a run uploads nothing.

PyPI and crates.io trust the workflow file `release.yml` of this repository with the environments `pypi` and `crates-io`. A new PyPI project can use a pending publisher. For a crate that crates.io does not know yet, store a scoped `CARGO_REGISTRY_TOKEN` in the environment `crates-io`, and remove it once the crate has its trusted publisher.

The workflow `docs` publishes the manual of `main` on GitHub Pages and on the Cloudflare Pages project `rginstanton-docs` from one build. It then waits until https://rginstanton.rgoswami.me serves that commit. The environment `github-pages` holds the Cloudflare account ID and a token with Pages Write access.
