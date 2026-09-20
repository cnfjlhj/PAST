from __future__ import annotations

import json
import re
import unittest
from html.parser import HTMLParser
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
DATA = json.loads((DOCS / "assets/data.js").read_text().removeprefix("window.PAST_DATA=").removesuffix(";\n"))


class SiteTests(unittest.TestCase):
    def test_current_only_label_is_public_facing(self):
        titles = [method["title"] for task in DATA["tasks"] for method in task["methods"]]
        titles += [method["title"] for task in DATA["comparison"] for method in task["methods"]]
        self.assertNotIn("TTT-Discover", titles)
        self.assertIn("Current-only", titles)

    def test_fixed_update_replication(self):
        replication = DATA["replication"]["fixedUpdates"]
        self.assertEqual(len(replication["tasks"]), 3)
        lanes = [lane for task in replication["tasks"] for lane in task["lanes"]]
        self.assertEqual(len(lanes), 9)
        self.assertTrue(all(lane["orientedGain"] > 0 for lane in lanes))

    def test_matched_rollout_replication(self):
        matched = DATA["replication"]["matchedRollouts"]
        self.assertEqual(matched["budget"], 3200)
        self.assertEqual([task["wins"] for task in matched["tasks"]], [3, 3, 2])
        for task in matched["tasks"]:
            if task["direction"] == "max":
                self.assertGreater(task["progressEMAMean"], task["currentOnlyMean"])
            else:
                self.assertLess(task["progressEMAMean"], task["currentOnlyMean"])

    def test_all_batch_ac1_uniform_endpoint(self):
        ac1 = next(task for task in DATA["comparison"] if task["id"] == "ac1")
        uniform = next(method for method in ac1["methods"] if method["id"] == "past_uniform")
        self.assertAlmostEqual(uniform["points"][-1]["y"], 1.5084989176364538)

    def test_replication_surface_exists(self):
        html = (DOCS / "index.html").read_text()
        self.assertIn('id="matched-replication-rows"', html)
        self.assertIn("all nine aligned lanes", html)
        self.assertNotIn('id="code-link"', html)
        self.assertIn("Recorded examples", html)
        script = (DOCS / "app.js").read_text()
        self.assertNotIn("configureCodeLink", script)


    def test_static_javascript_targets_exist(self):
        html = (DOCS / "index.html").read_text()
        script = (DOCS / "app.js").read_text()
        ids = set(re.findall(r'\bid="([^"]+)"', html))
        targets = set(re.findall(r'\$\("#([A-Za-z0-9_-]+)"\)', script))
        anchors = {
            target
            for target in re.findall(r'href="#([^"]+)"', html)
            if not target.startswith("i-")
        }
        self.assertFalse(anchors - ids)
        optional_targets = {"hero-play", "hero-scene-desktop", "hero-scene-mobile"}
        self.assertFalse(targets - ids - optional_targets)

    def test_standalone_has_no_external_script_or_stylesheet(self):
        output = DOCS / "past-project-page.html"
        self.assertTrue(output.is_file(), "run scripts/build_standalone.py first")

        class Resources(HTMLParser):
            def __init__(self):
                super().__init__()
                self.external = []

            def handle_starttag(self, tag, attrs):
                attrs = dict(attrs)
                src = attrs.get("src")
                if tag in {"script", "img"} and src and not src.startswith("data:"):
                    self.external.append(src)
                href = attrs.get("href")
                if tag == "link" and attrs.get("rel") == "stylesheet" and href:
                    self.external.append(href)

        parser = Resources()
        parser.feed(output.read_text())
        self.assertFalse(parser.external)
        self.assertLess(output.stat().st_size, 1_000_000)
        self.assertIn("window.PAST_STANDALONE=true", output.read_text())


if __name__ == "__main__":
    unittest.main()
