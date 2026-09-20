#!/usr/bin/env python3
"""Build one self-contained HTML page from docs/ without network access."""

from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
OUTPUT = DOCS / "past-project-page.html"


def build() -> Path:
    html = (DOCS / "index.html").read_text()
    replacements = {
        '<link rel="stylesheet" href="styles.css" />': "<style>" + (DOCS / "styles.css").read_text() + "</style>",
        '<script src="assets/data.js" defer></script>': "",
        '<script src="app.js" defer></script>': "",
    }
    for before, after in replacements.items():
        if html.count(before) != 1:
            raise RuntimeError(f"expected exactly one resource marker: {before}")
        html = html.replace(before, after)
    html = re.sub(r"^[ \t]+$", "", html, flags=re.MULTILINE)

    script = (DOCS / "assets/data.js").read_text() + "\nwindow.PAST_STANDALONE=true;\n" + (DOCS / "app.js").read_text()
    if "</script" in script.lower():
        raise RuntimeError("embedded JavaScript contains a closing script tag")

    icon_license = (DOCS / "assets/icons/LICENSE").read_text().replace("--", "")
    html = html.replace("</body>", f"<!-- {icon_license} -->\n<script>{script}</script>\n</body>")
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(html)
    return OUTPUT


if __name__ == "__main__":
    output = build()
    print(f"wrote {output} ({output.stat().st_size:,} bytes)")
