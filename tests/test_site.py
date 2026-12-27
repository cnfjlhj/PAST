from __future__ import annotations

import base64
import json
import re
import subprocess
import sys
import tempfile
import unittest
from html.parser import HTMLParser
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
HTML = (DOCS / "index.html").read_text(encoding="utf-8")
# Keep checking the archived data export separately from the live page.
DATA = json.loads((DOCS / "assets/data.js").read_text(encoding="utf-8").removeprefix("window.PAST_DATA=").removesuffix(";\n"))


class SiteTests(unittest.TestCase):
    def test_current_only_label_is_public_facing(self):
        titles = [method["title"] for task in DATA["tasks"] for method in task["methods"]]
        titles += [method["title"] for task in DATA["comparison"] for method in task["methods"]]
        self.assertNotIn("TTT-Discover", titles)
        self.assertIn("Current-only", titles)

    def test_archived_replication_lanes(self):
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
        # CP26 uses descriptive runs. Only AC1 and Erdős are paired by seed.
        self.assertIn('id="rep-table"', HTML)
        self.assertIn('id="rep-key"', HTML)
        self.assertEqual(re.findall(r'data-rep="(\d+)"', HTML), ["50", "3200"])
        self.assertIn('href="https://github.com/cnfjlhj/PAST"', HTML)
        self.assertNotIn('id="full-archive"', HTML)
        self.assertNotIn("../index.html", HTML)
        self.assertNotIn("configureCodeLink", HTML)

    def test_live_budgets_and_run_labels(self):
        match = re.search(r'<script\b[^>]*\bid="past-data"[^>]*>(.*?)</script>', HTML, re.S)
        self.assertIsNotNone(match)
        live = json.loads(match.group(1))
        expected = {"cp26": ["R1", "R2", "R3"], "ac1": ["S0", "S1", "S2"], "erdos": ["S0", "S1", "S2"]}
        self.assertEqual({task["id"] for task in live["tasks"]}, set(expected))
        for task in live["tasks"]:
            titles = [method["title"] for method in task["methods"]]
            self.assertIn("Current-only", titles)
            self.assertNotIn("TTT-Discover", titles)
        for budget, expected_wins in (("replication50", 6), ("replication3200", 5)):
            rows = live[budget]
            self.assertEqual({row["taskId"] for row in rows}, set(expected))
            paired_wins = 0
            for task, labels in expected.items():
                runs = [row for row in rows if row["taskId"] == task
                        and row["label"] not in ("Mean", "Sample SD")]
                self.assertEqual([row["label"] for row in runs], labels)
                if task != "cp26":
                    paired_wins += sum(float(row["past"]) < float(row["cur"]) for row in runs)
            self.assertEqual(paired_wins, expected_wins, budget)

    def test_static_javascript_targets_exist(self):
        # Only check scripts used by index.html. The older app.js is not loaded.
        ids = set(re.findall(r'\bid="([^"]+)"', HTML))
        targets = set(re.findall(r"""(?:getElementById|byId)\(\s*["']([\w-]+)["']\)""", HTML))
        targets.update(re.findall(r"""document\.querySelector(?:All)?\(["']#([\w-]+)""", HTML))
        anchors = set(re.findall(r'href="#([^"]+)"', HTML))
        controls = set(re.findall(r'aria-controls="([^"]+)"', HTML))
        self.assertIn("rep-table", targets)
        self.assertIn("tree-art", targets)
        self.assertFalse((targets | anchors | controls) - ids)

    def test_standalone_build(self):
        # Exercise the CLI in isolation. The published path is a redirect.
        redirect = DOCS / "past-project-page.html"
        original = redirect.read_bytes()
        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp) / "exports" / "page.html"
            subprocess.run(
                [sys.executable, str(ROOT / "scripts/build_standalone.py"), "--output", str(output)],
                cwd=temp, check=True, stdout=subprocess.PIPE,
            )
            html = output.read_text(encoding="utf-8")
        self.assertEqual(redirect.read_bytes(), original)
        self.assertIn("window.PAST_STANDALONE=true", html)
        self.assertIn('download="past-overview.mp4"', html)
        self.assertNotIn('href="assets/', html)
        self.assertEqual(html.count("data:video/mp4;base64,"), 1)

        class Resources(HTMLParser):
            def __init__(self):
                super().__init__()
                self.external = []
                self.media = {}

            def handle_starttag(self, tag, attrs):
                values = dict(attrs)
                for key in ("src", "poster", "srcset"):
                    if key in values and not values[key].startswith("data:"):
                        self.external.append(values[key])
                if tag == "link" and not values.get("href", "").startswith("data:"):
                    self.external.append(values.get("href"))
                if tag == "video":
                    self.media["mp4"] = values["src"]
                    self.media["webp"] = values["poster"]
                if tag == "track":
                    self.media["vtt"] = values["src"]

        parser = Resources()
        parser.feed(html)
        parser.close()
        self.assertFalse(parser.external)
        for ext, name, mime in (
            ("mp4", "past-overview.mp4", "video/mp4"),
            ("webp", "past-overview-poster.webp", "image/webp"),
            ("vtt", "past-overview.vtt", "text/vtt"),
        ):
            prefix, payload = parser.media[ext].split(",", 1)
            self.assertEqual(prefix, f"data:{mime};base64")
            self.assertEqual(base64.b64decode(payload, validate=True), (DOCS / "assets" / name).read_bytes())


if __name__ == "__main__":
    unittest.main()
