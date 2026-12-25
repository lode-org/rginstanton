<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/_static/logo-dark.svg">
  <img alt="rginstanton" src="docs/_static/logo-light.svg" width="288" height="72">
</picture>

# rginstanton

rginstanton computes tunneling paths and harmonic quantum transition-state rates. At a fixed energy it uses the line-integral nudged elastic band (LI-NEB), from Rust, C and Python. At a fixed temperature it uses ring polymers and arcs with harmonic tails, from Rust.

Install the released library from [crates.io](https://crates.io/crates/rginstanton) or [PyPI](https://pypi.org/project/rginstanton/). The [solver guide](https://rginstanton.rgoswami.me/guide.html) includes a worked Eckart barrier. The [eOn tutorial](https://eondocs.org/tutorials/lineb.html) runs a Morse barrier with a CON seed band.

The [getting started guide](https://rginstanton.rgoswami.me/guide.html) ([Org source](docs/orgmode/guide.org)) builds a Rust example, a native C consumer and the Python bindings. The [API reference](https://rginstanton.rgoswami.me/reference.html) ([Org source](docs/orgmode/reference.org)) describes callback shapes, units, phase counts and rate observations. The [LI-NEB tutorial](https://rginstanton.rgoswami.me/lineb.html) ([Org source](docs/orgmode/lineb.org)) covers fixed-energy optimization. The [GPRidge active-learning tutorial](https://rginstanton.rgoswami.me/gpridge-active.html) ([Org source](docs/orgmode/gpridge-active.org)) covers multi-pass surrogate LI-NEB, decoupled support-subset Hessian rates (`lineb_rate_from_hessians`), and off-stationary molecular Ward rigid-column Hessian completion (`hqtst_rate_ward_interpolated_hessian_supports`, `ward_cartesian_hessian`). The [Goswami factor guide](https://rginstanton.rgoswami.me/goswami.html) ([Org source](docs/orgmode/goswami.org)) covers turning-point quadrature and thermal flux integration. The [Host-stepped LI-NEB](https://rginstanton.rgoswami.me/line-neb.html) ([Org source](docs/orgmode/line-neb.org)) page seeds a band from a saddle, steps it from Rust and integrates along the converged path. The [Instantons at a fixed temperature](https://rginstanton.rgoswami.me/thermal.html) ([Org source](docs/orgmode/thermal.org)) page finds closed paths, computes their rate and saves evaluations with a model. [A geodesic start](https://rginstanton.rgoswami.me/geodesic.html) ([Org source](docs/orgmode/geodesic.org)) builds the first path of that search from a minimum, a saddle and a period. [Theory and comparison](https://rginstanton.rgoswami.me/theory.html) ([Org source](docs/orgmode/theory.org)) derives the rate and compares it with ring-polymer instanton codes.

To build the HTML manual from its Org sources, run `uv run --script docs/build.py --output target/site` and open `target/site/index.html`. The manual displays the package version of the checkout.

The solver accepts energy and gradient callbacks. The optional `rgpot` Cargo feature connects a native rgpot engine and its persistent result cache to the same solver. An eOn client can link the native library independently.

The extraction source is the registry archive `rgsaddle-0.8.0.crate`, SHA-256 `779b28b7d0e502314eebc67269a2d2b6af607dc751c06867cd11b9a6ffc61e8f`. See [LICENSE](LICENSE) and [third-party notices](LICENSES/NOTICE.txt).

## Publishing a release

Build the candidate with CI and run the **Publish distributions** workflow manually on the candidate ref with the proposed tag (for example, `v0.1.0`). A manual run stages the Cargo archive, Python source distribution and wheels for inspection and uploads nothing.

Pushing a version tag builds, tests and stages the same distributions and uploads them to PyPI and crates.io. The tag has to match the versions in `Cargo.toml` and `pyproject.toml`. A GitHub release for the tag attaches the distributions of that run. When the tag has no successful run, the release stages its own tested build.

To publish the Python files of a manual staging run, select the version tag for the staging run. Then run **Publish distributions** on `main` with the same tag and the staging run's numeric ID in `verified_run`. The workflow checks the source repository, workflow, tag, commit and successful result before uploading the tested files to PyPI.

The crate does not have to wait for the wheels. When the run of a tag has built and tested the crate but has no runner for one of the wheels, run **Publish distributions** on `main` with that tag and the numeric ID of that run in `crate_run`. The workflow checks the source repository, workflow, tag and commit and that the job of the crate has passed. It compares the tested archive with a new one made from the tag and uploads only the crate. When the wheels are complete, the run of the tag compares the digest on crates.io with its own archive.

For the first crates.io publication, configure a scoped `CARGO_REGISTRY_TOKEN` with permission to publish the crate in the `crates-io` GitHub environment. Once the crate exists, configure its trusted publisher for this repository, workflow `release.yml` and environment `crates-io`, then remove the bootstrap secret. For PyPI, configure the trusted publisher with the same repository and workflow and environment `pypi`. A new PyPI project can use a pending publisher. The workflow compares the published registry digests with the staged files.

The Documentation workflow publishes the static manual from `main` and release tags.
GitHub Pages and the `rginstanton-docs` Cloudflare Pages project use the same
artifact. The workflow checks the deployed source revision and both LI-NEB
pages on each public host. The `github-pages` environment holds the Cloudflare
account ID and a token with Pages Write access.
