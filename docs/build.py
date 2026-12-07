# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "pypandoc-binary==1.17",
#   "shibuya==2026.1.9",
#   "sphinx==8.2.3",
#   "sphinxcontrib-bibtex==2.7.0",
#   "sphinx-design==0.8.0",
#   "sphinx-copybutton==0.5.2",
#   "sphinxext-opengraph==0.13.0",
#   "sphinx-sitemap==2.9.1",
# ]
# ///
"""Export the Org manual and build a standalone version of the HTML site."""
import argparse
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import tomllib

import pypandoc

from check_links import check_links

DOCS = Path(__file__).resolve().parent
ROOT = DOCS.parent


def _build_llms_full() -> str:
    """Concatenate docs/llms.txt and every Org source page into llms-full.txt."""
    parts = [(DOCS / "llms.txt").read_text(encoding="utf-8").strip()]
    for org in sorted((DOCS / "orgmode").glob("*.org")):
        parts.append(f"## Source: docs/orgmode/{org.name}\n\n" + org.read_text(encoding="utf-8").strip())
    return "\n\n---\n\n".join(parts) + "\n"


def main():
    version = tomllib.loads((ROOT / "Cargo.toml").read_text())["package"]["version"]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", default=version, help="version label shown in the manual")
    parser.add_argument("--output", type=Path, required=True, help="HTML output directory")
    parser.add_argument("--base-url", default="https://rginstanton.rgoswami.me/",
                        help="absolute documentation root for canonical URLs")
    args = parser.parse_args()
    head = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"],
                          text=True, capture_output=True)
    env = {**os.environ, "RGINSTANTON_DOC_REF": head.stdout.strip() or f"v{version}"}
    with tempfile.TemporaryDirectory(prefix="rginstanton-docs-") as tmp:
        source = Path(tmp) / "source"
        source.mkdir()
        for org in sorted((DOCS / "orgmode").glob("*.org")):
            subprocess.run([pypandoc.get_pandoc_path(), "--from=org", "--to=rst",
                            "--standalone", "--wrap=none", "--lua-filter", DOCS / "links.lua",
                            "--output", source / org.with_suffix(".rst").name, org], env=env, check=True)
        out_dir = args.output.resolve()
        subprocess.run([sys.executable, "-m", "sphinx", "-W", "--keep-going",
                        "-b", "html", "-c", DOCS, "-d", Path(tmp) / "doctrees",
                        "-D", f"version={args.version}", "-D", f"release={args.version}",
                        "-D", f"html_title=rginstanton {args.version}",
                        "-D", f"html_baseurl={args.base_url.rstrip('/')}/",
                        source, out_dir], check=True)
        (out_dir / "llms-full.txt").write_text(_build_llms_full(), encoding="utf-8")
        check_links(args.output)


if __name__ == "__main__":
    main()
