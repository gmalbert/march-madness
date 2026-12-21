import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from scripts.export_best_bets import build_export, timestamp

NOW = timestamp("2026-12-21T13:30:00Z")


def row(event_id=1, start="2026-12-21T17:00:00Z", generated="2026-12-21T10:00:00"):
    return {
        "game_info": {
            "game_id": event_id, "home_team": "Home", "away_team": "Away", "date": start,
            "home_moneyline": -250, "away_moneyline": 190,
        },
        "predictions": {"spread_prediction": -3.5, "spread_confidence_interval": [-6.5, -.5]},
        "generated_at": generated,
    }


class GridExportTests(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        self.input = Path(self.folder.name) / "predictions.json"

    def test_nested_forecast_is_research_only_even_with_moneyline_price(self):
        self.input.write_text(json.dumps([row()]))
        out = build_export(self.input, NOW)
        self.assertEqual(out["meta"]["status"], "release_hold")
        self.assertEqual(out["meta"]["season"], "2027")
        self.assertEqual(out["bets"], [])
        self.assertEqual(len(out["research_forecasts"]), 1)
        self.assertNotIn("odds", out["research_forecasts"][0])
        self.assertNotIn("edge", out["research_forecasts"][0])

    def test_rejects_started_stale_undated_and_conflicting_games(self):
        mixed = [
            row(1, "2026-12-21T13:30:00Z"), row(2, "2026-12-21"),
            row(3, generated="2026-12-19T04:00:00Z"), row(4), row(4, "2026-12-21T18:00:00Z"),
        ]
        self.input.write_text(json.dumps(mixed))
        out = build_export(self.input, NOW)
        self.assertEqual(out["research_forecasts"], [])
        self.assertEqual(out["meta"]["status"], "pipeline_pending")
        self.assertEqual(out["meta"]["forecast_audit_counts"], {
            "outside_window": 1, "missing_start": 1, "forecast_time_unverified_or_stale": 1,
            "conflicting_fixture": 1,
        })

    def test_missing_malformed_and_explicit_empty_are_distinct(self):
        self.assertEqual(build_export(self.input, NOW)["meta"]["status"], "pipeline_pending")
        self.input.write_text("{}")
        self.assertEqual(build_export(self.input, NOW)["meta"]["status"], "pipeline_failed")
        self.input.write_text("[]")
        self.assertEqual(build_export(self.input, NOW)["meta"]["status"], "no_picks")

    def test_workflow_cli_writes_research_export(self):
        self.input.write_text(json.dumps([row()]))
        output = self.input.with_name("export.json")
        subprocess.run([
            sys.executable, "scripts/export_best_bets.py", "--predictions", str(self.input),
            "--output", str(output), "--now", NOW.isoformat(),
        ], check=True, capture_output=True)
        self.assertEqual(json.loads(output.read_text())["meta"]["research_forecast_count"], 1)
