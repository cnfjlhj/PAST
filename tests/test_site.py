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

    def test_aligned_seed_replication(self):
        self.assertEqual(set(DATA["replication"]), {"cp26", "ac1", "erdos"})
        for task_id, task in DATA["replication"].items():
            lanes = task["lanes"]
            self.assertEqual([lane["lane"] for lane in lanes], ["S0", "S1", "S2"], task_id)
            self.assertTrue(all(lane["difference"] > 0 for lane in lanes), task_id)
            if task["direction"] == "max":
                self.assertTrue(all(lane["progressEMA"] > lane["currentOnly"] for lane in lanes), task_id)
            else:
                self.assertTrue(all(lane["progressEMA"] < lane["currentOnly"] for lane in lanes), task_id)
    def test_all_batch_ac1_uniform_endpoint(self):
        ac1 = next(task for task in DATA["comparison"] if task["id"] == "ac1")
        uniform = next(method for method in ac1["methods"] if method["id"] == "past_uniform")
        self.assertAlmostEqual(uniform["points"][-1]["y"], 1.508631164485681)

    def test_replication_surface_exists(self):
        html = (DOCS / "index.html").read_text()
        self.assertIn('id="replication-rows"', html)
        self.assertIn("Three aligned sampling-seed lanes on all tasks", html)
        self.assertIn('<meta name="robots" content="noindex, nofollow, noarchive" />', html)
        self.assertNotIn('id="full-archive"', html)
        self.assertNotIn("../index.html", html)
        self.assertNotIn('id="code-link"', html)
        self.assertIn("Additional evidence case", html)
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
        optional_targets = {"hero-play", "hero-scene-desktop", "hero-scene-mobile", "geometry-note"}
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
