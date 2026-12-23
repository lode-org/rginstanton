"""Tangents of the published nonoscillatory rule on the bands of bands.txt.

    uv run --with numpy python tests/reference/published_tangents.py \
        PATH_TO/ipi/utils/nebinstool.py >tests/reference/published.txt

The module belongs to the public code of Zhang et al., J. Chem. Theory
Comput. 21, 7517 (2025), https://github.com/Phyzch/i-pi-GPR-LINEB at commit
22125fd06dba5217d75942056fbd5af32f626098. Only the class of the tangents is
taken from it, so the rest of that package need not be installed.
"""

import ast
import pathlib
import sys

import numpy as np

CLASS = "Essentially_Nonoscillatory_Polynomial"


def rule(path):
    tree = ast.parse(pathlib.Path(path).read_text())
    tree.body = [n for n in tree.body if getattr(n, "name", None) == CLASS]
    scope = {"np": np}
    exec(compile(tree, path, "exec"), scope)
    return scope[CLASS]


def values(path):
    out = {}
    for line in path.read_text().splitlines():
        key, rows, columns, *entries = line.split(" ")
        out[key] = np.array(entries, dtype=float).reshape(int(rows), int(columns))
    return out


def main():
    tangents = rule(sys.argv[1])
    bands = values(pathlib.Path(__file__).with_name("bands.txt"))
    for band in ("barrier", "rising", "falling"):
        for order in range(1, 5):
            found = tangents(
                bands[f"{band}.path"], bands[f"{band}.energies"][:, 0], order
            ).compute_tangent_vector()[1:-1]
            entries = " ".join(f"{v:.17g}" for v in found.ravel())
            print(f"{band}.{order}", *found.shape, entries)


if __name__ == "__main__":
    main()
