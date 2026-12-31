"""Settings of the manual. CITATION.cff and meerkat.toml give the rest."""

import hashlib
import json
from pathlib import Path

extensions = ["sphinxcontrib.bibtex", "meerkat.sphinx_site"]

html_theme_options = {"accent_color": "indigo"}

# Cloudflare Pages reads _headers at the root of the site.
html_extra_path = ["_headers"]

# Escape closes the menu of the header, and a long identifier breaks after a separator.
html_js_files = ["nav-dismiss.js", "code-breaks.js"]

meerkat_nav_links = [
    {"title": "Versions", "url": "https://github.com/lode-org/rginstanton/tags"},
]


def _write_agent_skills(app, exception):
    if exception is not None or app.builder.name != "html":
        return
    out_dir = Path(app.outdir)
    base_url = (getattr(app.config, "html_baseurl", "") or "https://rginstanton.rgoswami.me").rstrip("/")
    skills = []
    for name, rel_path, description in (
        (
            "rginstanton-guide",
            "llms.txt",
            "Concise ring-polymer instanton theory, CLI, and Python/C++ usage guide for rginstanton.",
        ),
        (
            "rginstanton-full-reference",
            "llms-full.txt",
            "Complete concatenated rginstanton documentation manual in Markdown.",
        ),
    ):
        file_path = out_dir / rel_path
        if not file_path.is_file():
            continue
        digest = hashlib.sha256(file_path.read_bytes()).hexdigest()
        skills.append(
            {
                "name": name,
                "type": "guide",
                "description": description,
                "url": f"{base_url}/{rel_path}",
                "digest": f"sha256:{digest}",
            }
        )
    if not skills:
        return
    skills_dir = out_dir / ".well-known" / "agent-skills"
    skills_dir.mkdir(parents=True, exist_ok=True)
    (skills_dir / "index.json").write_text(
        json.dumps(
            {
                "$schema": "https://schemas.agentskills.io/discovery/0.2.0/schema.json",
                "skills": skills,
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )


def setup(app):
    app.connect("build-finished", _write_agent_skills, priority=950)
