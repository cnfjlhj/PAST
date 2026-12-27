#!/usr/bin/env python3
"""Export the live PAST page and its media as a single offline HTML file."""

from __future__ import annotations

import argparse
from base64 import b64encode
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
OUTPUT = ROOT / "outputs" / "past-project-page.html"


def _replace_once(html: str, marker: str, value: str) -> str:
    if html.count(marker) != 1:
        raise ValueError(f"Expected exactly one marker in docs/index.html: {marker}")
    return html.replace(marker, value, 1)


def build(output: Path = OUTPUT) -> Path:
    # The deployed page already embeds its charts, data, styles, and figures.
    # Keep the tracked redirect in docs/ intact when exporting locally.
    source = DOCS / "index.html"
    if output.resolve() == source.resolve():
        raise ValueError("The export cannot overwrite docs/index.html")
    html = source.read_text(encoding="utf-8")
    for attr, name, mime in (
        ("poster", "past-overview-poster.webp", "image/webp"),
        ("src", "past-overview.vtt", "text/vtt"),
        ("src", "past-overview.mp4", "video/mp4"),
    ):
        path = DOCS / "assets" / name
        content = path.read_bytes()
        if not content:
            raise ValueError(f"Empty media file: {path}")
        payload = b64encode(content).decode("ascii")
        html = _replace_once(
            html, f'{attr}="assets/{name}"', f'{attr}="data:{mime};base64,{payload}"'
        )

    # A download link can reuse the player's source without duplicating the MP4.
    html = _replace_once(
        html,
        '<a href="assets/past-overview.mp4">Open video directly (MP4)</a>',
        '<a id="offline-mp4" href="#overview-video" download="past-overview.mp4">'
        'Save video (MP4)</a>',
    )
    license_text = (DOCS / "assets/icons/LICENSE").read_text(encoding="utf-8")
    footer = """<script>
    window.PAST_STANDALONE=true;
    document.getElementById("offline-mp4").href = document.getElementById("overview-video").src;
    </script>
    </body>"""
    html = _replace_once(html, "</body>", f"<!-- {license_text.replace('--', '')} -->\n{footer}")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(html, encoding="utf-8")
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT, help="Destination HTML path")
    destination = build(parser.parse_args().output)
    print(f"wrote {destination} ({destination.stat().st_size:,} bytes)")
