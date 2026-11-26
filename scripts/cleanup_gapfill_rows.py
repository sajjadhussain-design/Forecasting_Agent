"""Remove fake/gap-fill ingestion rows and reset their retry ledger.

Dry-run by default. The script deletes rows whose ``source`` is a known
non-real placeholder (``upag_dash_6h_gapfill`` / ``upag_dash_no_data``) from
``observations`` and ``daily_price_observations``, drops the matching rows from
the daily price CSV, and clears the per-date retry/empty-date state so the
scheduled job (or ``--recovery`` / ``--force``) can re-fetch real values.

Examples:
    python scripts/cleanup_gapfill_rows.py
    python scripts/cleanup_gapfill_rows.py --date 2026-11-18 --date 2026-11-19 --apply
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src" / "data_layer"))

import db_client  # noqa: E402
import history_store  # noqa: E402

FAKE_SOURCES = sorted(history_store.UPAG_NON_REAL_SOURCES)


def _dates_from_db(db) -> list[str]:
    found = set()
    for collection in ("observations", "daily_price_observations"):
        for doc in db[collection].find(
                {"source": {"$in": FAKE_SOURCES}}, {"timestamp": 1}):
            found.add(str(doc["timestamp"]))
    return sorted(found)


def _csv_match_count(path: Path, dates: list[str]) -> int:
    if not path.is_file():
        return 0
    source = pd.read_csv(path, encoding="utf-8-sig")
    date_column = "date" if "date" in source.columns else "timestamp"
    if date_column not in source.columns:
        return 0
    parsed = pd.to_datetime(source[date_column], errors="coerce").dt.normalize()
    return int(parsed.isin({pd.Timestamp(day).normalize() for day in dates}).sum())


def _drop_csv_rows(path: Path, dates: list[str]) -> tuple[int, int]:
    if not path.is_file():
        return 0, 0
    source = pd.read_csv(path, encoding="utf-8-sig")
    date_column = "date" if "date" in source.columns else "timestamp"
    if date_column not in source.columns:
        return 0, len(source)
    parsed = pd.to_datetime(source[date_column], errors="coerce").dt.normalize()
    targets = {pd.Timestamp(day).normalize() for day in dates}
    mask = parsed.isin(targets)
    kept = source.loc[~mask]
    if mask.any():
        kept.to_csv(path, index=False, encoding="utf-8-sig")
    return int(mask.sum()), len(kept)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--date", action="append", default=None,
                        help="ISO date to clean (repeatable). Without dates, all fake rows are removed.")
    parser.add_argument("--apply", action="store_true", help="Actually delete rows (default: dry-run).")
    args = parser.parse_args(argv)

    db = db_client.get_db()
    dates = sorted(set(args.date or []) or _dates_from_db(db))
    if not dates:
        print(json.dumps({"status": "ok", "message": "No fake rows found.", "fake_sources": FAKE_SOURCES}, indent=2))
        return 0

    observations = db.observations.count_documents(
        {"timestamp": {"$in": dates}, "source": {"$in": FAKE_SOURCES}})
    daily = db.daily_price_observations.count_documents(
        {"timestamp": {"$in": dates}, "source": {"$in": FAKE_SOURCES}})
    ledger = db[history_store.UPAG_STATE_COLLECTION].count_documents({"date": {"$in": dates}})
    empty = db[history_store.UPAG_EMPTY_COLLECTION].count_documents({"date": {"$in": dates}})
    if args.apply:
        csv_removed, csv_remaining = _drop_csv_rows(history_store.DAILY_PRICE_CSV_PATH, dates)
    else:
        csv_removed = _csv_match_count(history_store.DAILY_PRICE_CSV_PATH, dates)
        csv_remaining = 0

    if args.apply:
        for collection in ("observations", "daily_price_observations"):
            db[collection].delete_many({"timestamp": {"$in": dates}, "source": {"$in": FAKE_SOURCES}})
        db[history_store.UPAG_STATE_COLLECTION].delete_many({"date": {"$in": dates}})
        db[history_store.UPAG_EMPTY_COLLECTION].delete_many({"date": {"$in": dates}})

    print(json.dumps({
        "status": "applied" if args.apply else "dry_run",
        "fake_sources": FAKE_SOURCES,
        "dates": dates,
        "observations_deleted": observations,
        "daily_price_observations_deleted": daily,
        "daily_csv_rows_deleted": csv_removed,
        "daily_csv_rows_remaining": csv_remaining,
        "ledger_docs_deleted": ledger if args.apply else 0,
        "empty_date_docs_deleted": empty if args.apply else 0,
        "next_step": "Run pull_upag_dash.py --force --from <date> --to <date> (or restart the API for recovery).",
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
