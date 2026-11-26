"""One-off (idempotent): seed the `backtest` MongoDB collection from the CSV.

Usage:
    .venv\\Scripts\\python.exe scripts\\import_backtest_csv.py            # upsert by date
    .venv\\Scripts\\python.exe scripts\\import_backtest_csv.py --replace  # drop + re-import
    .venv\\Scripts\\python.exe scripts\\import_backtest_csv.py --dry-run  # report only

The CSV is the offline backtest evidence (AP retail, through 2026-11-15).
After import, the daily extension in the API keeps the collection growing.
"""
import argparse
import csv
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "data_layer"))

import db_client  # noqa: E402

CSV_PATH = ROOT / "data" / "backtest" / "AP_Onion_Forecast_vs_Actual.csv"
COLLECTION = "backtest"


def _parse_date(value: str) -> str:
    return datetime.strptime(value.strip(), "%Y-%m-%d").date().isoformat()


def _to_float(value) -> float | None:
    if value is None:
        return None
    text = str(value).strip()
    if text == "" or text.lower() == "nan":
        return None
    return float(text)


def load_rows() -> list[dict]:
    rows = []
    with CSV_PATH.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        for raw in reader:
            rows.append({
                "date": _parse_date(raw["timestamp"]),
                "actual": _to_float(raw["AP_Retail_Actual"]),
                "forecast": _to_float(raw["AP_Retail_Forecasted"]),
                "lower": _to_float(raw["AP_Retail_Lower_Bound"]),
                "upper": _to_float(raw["AP_Retail_Upper_Bound"]),
            })
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Seed the backtest collection from CSV.")
    parser.add_argument("--replace", action="store_true", help="Drop the collection first.")
    parser.add_argument("--dry-run", action="store_true", help="Report counts only.")
    args = parser.parse_args()

    rows = load_rows()
    print(f"CSV rows: {len(rows)} ({rows[0]['date']} .. {rows[-1]['date']})")

    db = db_client.get_db()
    col = db[COLLECTION]
    print(f"database: {db.name}, collection: {COLLECTION}, existing docs: {col.count_documents({})}")

    if args.dry_run:
        return

    if args.replace:
        dropped = col.drop()
        col = db[COLLECTION]
        print("dropped collection")

    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    inserted = updated = skipped = 0
    for row in rows:
        doc = {
            "date": row["date"],
            "actual": row["actual"],
            "forecast": row["forecast"],
            "lower": row["lower"],
            "upper": row["upper"],
            "source": "csv_backtest",
            "origin": None,
            "updated_at": now,
        }
        result = col.update_one({"date": row["date"]}, {"$setOnInsert": doc}, upsert=True)
        if result.upserted_id is not None:
            inserted += 1
        elif result.modified_count:
            updated += 1
        else:
            skipped += 1

    # Ensure unique index on date.
    try:
        col.create_index("date", unique=True)
    except Exception as exc:
        print(f"index note: {exc}")

    print(f"inserted={inserted} updated={updated} skipped(already present)={skipped}")
    print(f"total docs now: {col.count_documents({})}")


if __name__ == "__main__":
    main()
