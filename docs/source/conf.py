"""Settings of the manual. CITATION.cff and meerkat.toml give the rest."""

import hashlib
import json
from pathlib import Path

extensions = ["sphinxcontrib.bibtex", "meerkat.sphinx_site"]

html_theme_options = {"accent_color": "indigo"}

# Cloudflare Pages reads _headers and _routes.json at the root of the site.
html_extra_path = ["_headers", "_routes.json"]

# Escape closes the menu of the header, and a long identifier breaks after a separator.
html_js_files = ["nav-dismiss.js", "code-breaks.js", ("js/webmcp.js", {"defer": "defer"})]

meerkat_nav_links = [
    {"title": "Versions", "url": "https://github.com/lode-org/rginstanton/tags"},
]


def _write_agent_skills(app, exception):
    if exception is not None or app.builder.name != "html":
        return
    out_dir = Path(app.outdir)
    base_url = (getattr(app.config, "html_baseurl", "") or "https://rginstanton.rgoswami.me").rstrip("/")
    skill_slug = "rginstanton"
    skill_desc = (
        "Look up rginstanton ring-polymer instanton theory, tunneling rate CLI options, "
        "and Python/C++ usage documentation."
    )
    skill_md = "\n".join(
        [
            "---",
            f"name: {skill_slug}",
            f"description: {skill_desc}",
            "version: 1.0.0",
            "---",
            "",
            "# rginstanton Guide",
            "",
            "Use this skill when computing quantum tunneling rates and ring-polymer instanton pathways with rginstanton.",
            "",
            "## Discovery endpoints",
            "",
            f"- Concise guide: `{base_url}/llms.txt`",
            f"- Full manual: `{base_url}/llms-full.txt`",
            f"- Security contact (RFC 9116): `{base_url}/.well-known/security.txt`",
            f"- XML sitemap: `{base_url}/sitemap.xml`",
            "",
            "## Content negotiation",
            "",
            f"Request public pages on `{base_url}/` with `Accept: text/markdown` to receive Markdown with `x-markdown-tokens`, `Vary: Accept`, `Content-Signal`, and RFC 8288 `Link` headers.",
            "",
        ]
    )
    skills_dir = out_dir / ".well-known" / "agent-skills"
    skill_dir = skills_dir / skill_slug
    skill_dir.mkdir(parents=True, exist_ok=True)
    skill_path = skill_dir / "SKILL.md"
    skill_path.write_text(skill_md, encoding="utf-8")
    digest = hashlib.sha256(skill_path.read_bytes()).hexdigest()
    (skills_dir / "index.json").write_text(
        json.dumps(
            {
                "$schema": "https://schemas.agentskills.io/discovery/0.2.0/schema.json",
                "skills": [
                    {
                        "name": skill_slug,
                        "type": "skill-md",
                        "description": skill_desc,
                        "url": f"{base_url}/.well-known/agent-skills/{skill_slug}/SKILL.md",
                        "digest": f"sha256:{digest}",
                    }
                ],
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    (out_dir / ".well-known" / "security.txt").write_text(
        "-----BEGIN PGP SIGNED MESSAGE-----\n"
        "Hash: SHA512\n"
        "\n"
        "Contact: mailto:rgoswami@ieee.org\n"
        "Expires: 2027-12-31T23:59:59Z\n"
        "Encryption: openpgp4fpr:74b1f67d8e43a94a755407689ccce36402cb49a6\n"
        "Preferred-Languages: en\n"
        "Canonical: https://rginstanton.rgoswami.me/.well-known/security.txt\n"
        "\n"
        "-----BEGIN PGP SIGNATURE-----\n"
        "\n"
        "iHUEARYKAB0WIQTLWnIjE7Jxfx+YNxaG0nKo6W94UwUCazcYogAKCRCG0nKo6W94\n"
        "U2jdAP967SDcCuCLLTIcF6LvN0zdUtIGF9qWuXjCr+LwGmkz5QEA9iHCrFi3PnCW\n"
        "3XPK1hPVjoyNVr7Quq9y6yWDazRsVQg=\n"
        "=k/KN\n"
        "-----END PGP SIGNATURE-----\n",
        encoding="utf-8",
    )


def _inject_color_scheme(app, pagename, templatename, context, doctree):
    metatags = context.get("metatags", "")
    if 'name="color-scheme"' not in metatags:
        metatags += '<meta name="color-scheme" content="light dark">\n'
    if 'type="text/markdown"' not in metatags:
        address = context["pathto"]("llms.txt", 1)
        metatags += f'<link rel="alternate" type="text/markdown" href="{address}" title="Markdown edition">\n'
    context["metatags"] = metatags


def setup(app):
    app.connect("html-page-context", _inject_color_scheme)
    app.connect("build-finished", _write_agent_skills, priority=950)
