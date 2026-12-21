"""Export current NCAAB forecasts as research, not unvalidated priced picks."""

import argparse
import json
import math
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path

PREDS_PATH = Path("data_files/upcoming_game_predictions.json")
OUT_PATH = Path("data_files/best_bets_today.json")
LOOKAHEAD = timedelta(days=7)
MAX_FORECAST_AGE = timedelta(hours=36)


def timestamp(value: object, *, allow_naive_utc: bool = False) -> datetime | None:
    if not isinstance(value, str) or "T" not in value.replace(" ", "T"):
        return None
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None
    if parsed.tzinfo is None:
        if not allow_naive_utc:
            return None
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def load_forecasts(raw: object, now: datetime) -> tuple[list[dict], Counter]:
    if isinstance(raw, dict):
        raw = raw.get("games", raw.get("predictions"))
    if not isinstance(raw, list):
        raise ValueError("expected a forecast list or a games/predictions array")

    candidates: dict[str, list[dict]] = {}
    audit: Counter = Counter()
    for row in raw:
        if not isinstance(row, dict):
            audit["invalid_forecast"] += 1
            continue
        game = row.get("game_info", row)
        prediction = row.get("predictions", row)
        if not isinstance(game, dict) or not isinstance(prediction, dict):
            audit["invalid_forecast"] += 1
            continue
        start = timestamp(game.get("date") or game.get("game_time"))
        if not start:
            audit["missing_start"] += 1
            continue
        if not now < start <= now + LOOKAHEAD:
            audit["outside_window"] += 1
            continue
        # The historical generator uses a naive UTC generated_at on GitHub Actions.
        generated = timestamp(row.get("generated_at"), allow_naive_utc=True)
        if not generated or not now - MAX_FORECAST_AGE <= generated <= now:
            audit["forecast_time_unverified_or_stale"] += 1
            continue
        game_id = game.get("game_id")
        home = game.get("home_team")
        away = game.get("away_team")
        spread = prediction.get("spread_prediction", prediction.get("predicted_spread"))
        if (
            isinstance(game_id, bool) or not isinstance(game_id, (int, str)) or not str(game_id).strip()
            or not isinstance(home, str) or not home.strip()
            or not isinstance(away, str) or not away.strip()
            or isinstance(spread, bool) or not isinstance(spread, (int, float)) or not math.isfinite(spread)
        ):
            audit["invalid_forecast"] += 1
            continue
        event_id = str(game_id).strip()
        candidates.setdefault(event_id, []).append({
            "event_id": f"espn:{event_id}",
            "scheduled_start": start.isoformat(),
            "home_team": home,
            "away_team": away,
            "model_home_spread": spread,
            "reason": "no_validated_market_edge",
        })

    research = []
    for event_candidates in candidates.values():
        if any(candidate != event_candidates[0] for candidate in event_candidates[1:]):
            audit["conflicting_fixture"] += 1
            continue
        research.append(event_candidates[0])
    return sorted(research, key=lambda row: (row["scheduled_start"], row["event_id"])), audit


def build_export(path: Path, now: datetime) -> dict:
    research, audit = [], Counter()
    if not (now.month >= 11 or now.month <= 4):
        status, notes = "off_season", "NCAAB off-season"
    else:
        try:
            research, audit = load_forecasts(json.loads(path.read_text(encoding="utf-8")), now)
        except FileNotFoundError:
            status, notes = "pipeline_pending", "NCAAB forecast input not found"
        except (OSError, ValueError) as exc:
            status, notes = "pipeline_failed", f"Could not read NCAAB forecast input: {exc}"
        else:
            if research:
                status = "release_hold"
                notes = f"{len(research)} upcoming model forecasts; no validated market edge. Research only."
            elif audit.keys() - {"outside_window"}:
                status, notes = "pipeline_pending", "NCAAB has no current, verifiable forecast in the next 7 days"
            else:
                status, notes = "no_picks", "No upcoming NCAAB forecasts in the next 7 days"
    return {
        "meta": {
            "sport": "NCAAB", "model_version": "1.0.0", "generated_at": now.isoformat(),
            "season": str(now.year + (now.month >= 8)), "status": status, "notes": notes,
            "lookahead_days": 7, "research_forecast_count": len(research),
            "forecast_audit_counts": dict(audit),
        },
        "bets": [],
        "research_forecasts": research,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--predictions", type=Path, default=PREDS_PATH)
    parser.add_argument("--output", type=Path, default=OUT_PATH)
    parser.add_argument("--now", help="Timezone-aware ISO-8601 replay time.")
    args = parser.parse_args()
    now = timestamp(args.now) if args.now else datetime.now(timezone.utc)
    if now is None:
        parser.error("--now must be a timezone-aware ISO-8601 timestamp")
    payload = build_export(args.predictions, now)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(args.output.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    temporary.replace(args.output)
    print(f"[NCAAB] {payload['meta']['status']}: {payload['meta']['notes']}")


if __name__ == "__main__":
    main()
