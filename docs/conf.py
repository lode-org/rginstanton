"""Sphinx configuration for the Org manual."""
from pathlib import Path

project = "rginstanton"
author = "rginstanton developers"
copyright = "2026, Rohit Goswami"
extensions = [
    "sphinx.ext.mathjax",
    "sphinxcontrib.bibtex",
    "sphinx_copybutton",
    "sphinx_design",
    "sphinxext.opengraph",
    "sphinx_sitemap",
]
bibtex_bibfiles = [str(Path(__file__).resolve().parent / "references.bib")]

# Strip shell prompts and Python REPL markers when a code block is copied.
copybutton_prompt_text = r"\$ |>>> |\.\.\. "
copybutton_prompt_is_regexp = True

templates_path = ["_templates"]
html_theme = "shibuya"
html_static_path = ["_static"]
html_extra_path = ["_headers", "robots.txt", "llms.txt"]
html_css_files = ["custom.css"]
html_js_files = ["nav-dismiss.js", "code-breaks.js"]
html_logo = "_static/logo-light.svg"
html_favicon = "_static/favicons/favicon.svg"
html_show_sourcelink = False

# html_baseurl is injected by docs/build.py (`-D html_baseurl=...`). Open Graph
# reads that value in config-inited so the site URL is not copied here.
ogp_site_name = project
ogp_type = "website"
ogp_description_length = 155
ogp_image_alt = "rginstanton logo: indigo tile, pale barrier, and amber instanton loop"

html_theme_options = {
    "accent_color": "indigo",
    "dark_code": True,
    "globaltoc_expand_depth": 1,
    "light_logo": "_static/logo-light.svg",
    "dark_logo": "_static/logo-dark.svg",
    "github_url": "https://github.com/lode-org/rginstanton",
    "nav_links": [
        {"title": "Get started", "url": "guide"},
        {"title": "LI-NEB tutorial", "url": "lineb"},
        {"title": "GPRidge active", "url": "gpridge-active"},
        {"title": "Goswami", "url": "goswami"},
        {"title": "Theory", "url": "theory"},
        {"title": "API", "url": "reference"},
        {
            "title": "Ecosystem",
            "children": [
                {
                    "title": "gpridge",
                    "url": "https://github.com/TheochemUI/gpridge",
                    "summary": "Gaussian-process regression C ABI for atomistic potential surfaces",
                },
                {
                    "title": "eOn",
                    "url": "https://eondocs.org",
                    "summary": "Saddle point finding on potential energy surfaces",
                },
                {
                    "title": "rgpot",
                    "url": "https://rgpot.rgoswami.me",
                    "summary": "Potential-energy library and Cap'n Proto RPC server",
                },
                {
                    "title": "rgmin",
                    "url": "https://omnipotentrpc.github.io/rgmin",
                    "summary": "Local minimization over eindir objectives",
                },
                {
                    "title": "rgsaddle",
                    "url": "https://omnipotentrpc.github.io/rgsaddle",
                    "summary": "Band and minimum-mode saddle mechanics over rgmin",
                },
                {
                    "title": "rginstanton",
                    "url": "https://rginstanton.rgoswami.me",
                    "summary": "Fixed-energy instantons and quantum transition-state rates",
                },
                {
                    "title": "cpmdc",
                    "url": "https://cpmdc.rgoswami.me",
                    "summary": "C ABI layer for embedding OpenCPMD",
                },
                {
                    "title": "rgpycrumbs",
                    "url": "https://rgpycrumbs.rgoswami.me",
                    "summary": "Pure-Python computational library and CLI for chemical physics",
                },
                {
                    "title": "minimage",
                    "url": "https://lode-org.github.io/minimage",
                    "summary": "Minimum-image convention on a general parallelepiped",
                },
                {
                    "title": "linkcell",
                    "url": "https://docs.rs/linkcell",
                    "summary": "Periodic linked-cell k-nearest neighbour search",
                },
                {
                    "title": "readcon",
                    "url": "https://lode-org.github.io/readcon-core",
                    "summary": "Reference implementation of versioned CON checkpoints",
                },
                {
                    "title": "readcon-db",
                    "url": "https://lode-org.github.io/readcon-db",
                    "summary": "Mmap-backed CON campaign corpus store",
                },
                {
                    "title": "readcon-ops",
                    "url": "https://github.com/lode-org/readcon-ops",
                    "summary": "Comparisons and rigid alignment of coordinate frames",
                },
            ],
        },
        {"title": "Versions", "url": "https://github.com/lode-org/rginstanton/tags"},
    ],
}

html_context = {
    "source_type": "github",
    "source_user": "lode-org",
    "source_repo": "rginstanton",
    "source_version": "main",
    "source_docs_path": "/docs/orgmode/",
}

html_sidebars = {
    "**": [
        "sidebars/localtoc.html",
        "sidebars/edit-this-page.html",
        "sidebars/repo-stats.html",
    ],
}

# Published URLs have no language prefix. The default scheme would add /en/.
sitemap_url_scheme = "{link}"


def _opengraph_from_baseurl(app, config):
    """Point Open Graph at the html_baseurl injected for this build."""
    base = config.html_baseurl or ""
    if base and not base.endswith("/"):
        base = f"{base}/"
    config.ogp_site_url = base
    config.ogp_image = f"{base}_static/og-image.png" if base else ""


def _edit_org_source(app, pagename, templatename, context, doctree):
    """Link "Edit this page" at the Org source. The RST is generated."""
    org = Path(__file__).resolve().parent / "orgmode" / f"{pagename}.org"
    if not org.is_file():
        context["edit_source_link"] = lambda filename: None
        return
    url = (
        "https://github.com/"
        f"{html_context['source_user']}/{html_context['source_repo']}/blob/"
        f"{html_context['source_version']}{html_context['source_docs_path']}"
        f"{pagename}.org"
    )
    context["edit_source_link"] = lambda filename: url


def setup(app):
    app.connect("config-inited", _opengraph_from_baseurl)
    app.connect("html-page-context", _edit_org_source, priority=900)
