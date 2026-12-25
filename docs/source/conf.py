"""Settings of the manual. CITATION.cff and meerkat.toml give the rest."""

extensions = ["sphinxcontrib.bibtex", "meerkat.sphinx_site"]

html_theme_options = {"accent_color": "indigo"}

# Cloudflare Pages reads _headers at the root of the site.
html_extra_path = ["_headers"]

# Escape closes the menu of the header, and a long identifier breaks after a separator.
html_js_files = ["nav-dismiss.js", "code-breaks.js"]

meerkat_nav_links = [
    {"title": "Versions", "url": "https://github.com/lode-org/rginstanton/tags"},
]
