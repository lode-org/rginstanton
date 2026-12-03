"""Sphinx configuration for the Org manual."""
from pathlib import Path

project = "rginstanton"
author = "rginstanton developers"
extensions = ["sphinx.ext.mathjax", "sphinxcontrib.bibtex"]
bibtex_bibfiles = [str(Path(__file__).resolve().parent / "references.bib")]
html_theme = "shibuya"
html_theme_options = {
    "accent_color": "teal",
    "github_url": "https://github.com/lode-org/rginstanton",
    "nav_links": [{"title": "Versions", "url": "https://github.com/lode-org/rginstanton/tags"}],
}
html_static_path = ["_static"]
html_extra_path = ["_headers"]
html_js_files = [
    ("https://antics-api.turtletech.us/antics.js", {"defer": "defer"}),
    ("antics.js", {"defer": "defer"}),
]
html_show_sourcelink = False
