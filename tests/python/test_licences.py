"""The installed distribution carries the licence texts of the sources."""

from importlib.metadata import distribution
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def test_the_licence_texts_are_installed():
    expected = {Path("LICENSE"), *(path.relative_to(ROOT) for path in (ROOT / "LICENSES").glob("*.txt"))}
    installed = distribution("rginstanton")
    names = installed.metadata.get_all("License-File", [])
    assert {Path(name) for name in names} == expected, names
    for source in expected:
        suffix = ".dist-info/licenses/" + source.as_posix()
        (copy,) = (item for item in installed.files if item.as_posix().endswith(suffix))
        assert copy.locate().read_text(encoding="utf-8") == (ROOT / source).read_text(encoding="utf-8")
