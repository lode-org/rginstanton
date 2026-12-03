# rginstanton

rginstanton computes fixed-energy tunneling paths and harmonic quantum transition-state rates. Its name covers a family of instanton solvers under development. This release contains the line integral nudged elastic band (LI-NEB) algorithms from the public rgsaddle 0.8.0 release.

The [getting started guide](docs/guide.md) builds a Rust example, a native C consumer and the Python bindings. The [API reference](docs/reference.md) describes callback shapes, units, phase counts and rate observations. The [LI-NEB tutorial](docs/lineb.md) covers fixed-energy optimization and the [trajectory guide](docs/line-neb.md) explains MEP seeds and imaginary-time integration.

To build the HTML manual from its Org sources, run `uv run --script docs/build.py --output target/site` and open `target/site/index.html`. The manual displays the package version of the checkout.

The solver accepts energy and gradient callbacks. The optional `rgpot` Cargo feature connects a native rgpot engine and its persistent result cache to the same solver. An eOn client can link the native library independently.

The extraction source is the registry archive `rgsaddle-0.8.0.crate`, SHA-256 `779b28b7d0e502314eebc67269a2d2b6af607dc751c06867cd11b9a6ffc61e8f`. See [LICENSE](LICENSE) and [third-party notices](LICENSES/NOTICE.txt).
