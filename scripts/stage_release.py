"""Collect the tested wheels, Linux sdist and crate for a tagged release."""

import argparse
from email.parser import BytesParser
from pathlib import Path
import re
import shutil
import tarfile
import tomllib
import zipfile


def one(paths):
    items = list(paths)
    if len(items) != 1:
        raise ValueError(f"expected one artifact, found {items}")
    return items[0]


def check_package(metadata, version, filename):
    if (metadata["Name"], metadata["Version"]) != ("rginstanton", version):
        raise ValueError(f"unexpected package metadata in {filename}")


def stage(tag, artifacts, destination):
    if not re.fullmatch(r"v[0-9]+\.[0-9]+\.[0-9]+", tag):
        raise ValueError(f"expected a release tag, got {tag!r}")
    version = tag[1:]
    for filename, section in (("Cargo.toml", "package"), ("pyproject.toml", "project")):
        project = tomllib.loads(Path(filename).read_text())[section]
        if (project["name"], project["version"]) != ("rginstanton", version):
            raise ValueError(f"{filename} does not match {tag}")

    prefix = f"rginstanton-{version}"
    python_packages = []
    for runner, platform in (("ubuntu", "manylinux"), ("macos", "macosx"), ("windows", "win")):
        directory = artifacts / f"rginstanton-python312-{runner}-latest"
        wheel = one(directory.glob("*.whl"))
        if not wheel.name.startswith(f"{prefix}-cp312-cp312-{platform}"):
            raise ValueError(f"unexpected wheel from {runner}: {wheel.name}")
        with zipfile.ZipFile(wheel) as archive:
            metadata = archive.read(f"rginstanton-{version}.dist-info/METADATA")
        check_package(BytesParser().parsebytes(metadata), version, wheel)
        python_packages.append(wheel)
        if runner == "ubuntu":
            sdist = directory / f"{prefix}.tar.gz"
            with tarfile.open(sdist) as archive:
                with archive.extractfile(f"{prefix}/PKG-INFO") as stream:
                    check_package(BytesParser().parse(stream), version, sdist)
            python_packages.append(sdist)

    crate = artifacts / "rginstanton-crate" / f"{prefix}.crate"
    with tarfile.open(crate) as archive:
        with archive.extractfile(f"{prefix}/Cargo.toml") as stream:
            package = tomllib.load(stream)["package"]
        if (package["name"], package["version"]) != ("rginstanton", version):
            raise ValueError(f"unexpected Cargo package in {crate}")

    pypi = destination / "python"
    pypi.mkdir(parents=True, exist_ok=False)
    for path in python_packages:
        shutil.copyfile(path, pypi / path.name)
    shutil.copyfile(crate, destination / crate.name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tag")
    parser.add_argument("artifacts", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    stage(args.tag, args.artifacts, args.destination)
