"""Settings of the manual. CITATION.cff and meerkat.toml give the rest."""

extensions = ["sphinxcontrib.bibtex", "meerkat.sphinx_site"]

html_theme_options = {"accent_color": "indigo"}

# Cloudflare Pages reads _headers and _routes.json at the root of the site.
html_extra_path = ["_headers", "_routes.json"]

# Escape closes the menu of the header, and a long identifier breaks after a separator.
html_js_files = ["nav-dismiss.js", "code-breaks.js"]

meerkat_nav_links = [
    {"title": "Versions", "url": "https://github.com/lode-org/rginstanton/tags"},
]

meerkat_agent_skill_description = (
    "Look up rginstanton ring-polymer instanton theory, tunneling rate CLI options, "
    "and Python/C++ usage documentation."
)


def _name_markdown_edition(app, pagename, templatename, context, doctree):
    """Name the Markdown edition of the manual in the head of each page."""
    address = context["pathto"]("llms.txt", 1)
    context["metatags"] = context.get("metatags", "") + (
        f'<link rel="alternate" type="text/markdown" href="{address}" title="Markdown edition">\n'
    )


def setup(app):
    app.connect("html-page-context", _name_markdown_edition)
