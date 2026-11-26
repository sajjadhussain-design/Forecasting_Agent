# Command cheat-sheet — automated 6-hourly UPAg Dash ingestion

All commands assume you are in the project folder:

```powershell
cd "C:\Users\syamm\OneDrive\Desktop\Onion Forecastijng intelligence agent\Onion-Forecasting-Intelligence-Agent"
```

## 1. Daily-use commands (the job: `src\data_layer\pull_upag_dash.py`)

| Purpose | Command |
|---|---|
| Look without touching anything (zero DB writes) | `.venv\Scripts\python.exe src\data_layer\pull_upag_dash.py --dry-run --json` |
| Run the ingestion now (all missing dates through yesterday) | `.venv\Scripts\python.exe src\data_layer\pull_upag_dash.py --once --json` |
| Re-check last N days (source published late) | `.venv\Scripts\python.exe src\data_layer\pull_upag_dash.py --once --days 3 --json` |
| Explicit date window | `.venv\Scripts\python.exe src\data_layer\pull_upag_dash.py --once --from 2026-10-21 --to 2026-10-27 --json` |
| Only some states | `.venv\Scripts\python.exe src\data_layer\pull_upag_dash.py --once --states MP --json` |
| Full-history reconciliation (2022 → yesterday) | `.venv\Scripts\python.exe src\data_layer\pull_upag_dash.py --once --full-history --json` |

Window rule: every run checks the per-date/per-state ledger and requests only **unfilled** dates
through **yesterday = today (Asia/Kolkata) − 1**. If only yesterday is missing, only yesterday is
called; if data exists only up to the 21st on the 25th, the run fetches 22–24. Filled dates inside
the `UPAG_DASH_LOOKBACK_DAYS` (default 7) window are skipped without an API call. Empty responses
stay `pending_empty` and are retried every run until the date is `UPAG_DASH_EMPTY_GRACE_DAYS`
(default 1) old, then become blank `upag_dash_empty_dates` records.

## 2. Automated schedule (in-process, APScheduler)

The 6-hourly schedule no longer uses Windows Task Scheduler or cron: it lives
**inside the running API** as an APScheduler job (`src/api/main.py`) that fires
the existing `pull_upag_dash.run_once()` at **00:00 / 06:00 / 12:00 / 18:00
Asia/Kolkata** while the server runs.

- Requires `UPAG_DASH_ENABLED=1` in `config\.env` (any other value only skips
  the automated schedule; manual CLI runs still work). The startup log says
  which: "UPAg Dash ingestion schedule started in-process" or "disabled".
- One run at a time (`max_instances=1`); missed runs coalesce into a single
  catch-up run (1 h grace window). Runs missed while the API was fully stopped
  are skipped; the next run covers all unfilled dates through yesterday, or use `--recovery` /
  `--days N` for older ranges.
- Run exactly **one** API process/replica with the schedule enabled — every
  extra process would duplicate the runs (the lock file only serializes
  overlaps, it does not deduplicate).
- Never starts on Vercel/serverless deployments (`VERCEL` env detected).

**One-time migration (before relying on the in-process schedule):** remove the
legacy Windows task so it cannot double-fire against the API:

```powershell
schtasks /delete /tn "OnionUPAgDash6h" /f
```

Nothing is deleted automatically — do this manually, once per machine.

| Purpose | Command |
|---|---|
| Start the API (schedule comes with it) | `.venv\Scripts\python.exe src\api\backend.py` |
| Temporarily pause automated ingestion | set `UPAG_DASH_ENABLED=0` in `config\.env`, restart the API |
| Trigger a run right now | `.venv\Scripts\python.exe src\data_layer\pull_upag_dash.py --once --json` |
| Check schedule state | startup log line, or `GET /api/ingestion/status` (auth) |

## 3. API smoke checks

```powershell
# Backend health (open route, no token) — expect store_engine "mongodb" and model_loaded true
curl.exe http://127.0.0.1:8000/health

# Data/ingestion health (requires a JWT from POST /api/auth/login)
curl.exe -X POST -H "Content-Type: application/json" ^
  -d '{"username":"alice","password":"..."}' http://127.0.0.1:8000/api/auth/login
# → copy "access_token" from the response, then:
curl.exe -H "Authorization: Bearer <access_token>" http://127.0.0.1:8000/api/ingestion/status
curl.exe -H "Authorization: Bearer <access_token>" http://127.0.0.1:8000/api/data/status
```

## 4. Verification

```powershell
# Latest 3 dataset rows + their source label
.venv\Scripts\python.exe -c "import sys; sys.path.insert(0,'src/data_layer'); import history_store; [print(dict(d)) for d in history_store.get_db().observations.find({}, {'_id':0,'timestamp':1,'AP_retail_rs_per_metric_quintal':1,'source':1}, sort=[('timestamp',-1)], limit=3)]"

# Last 3 audit entries (one row per run)
.venv\Scripts\python.exe -c "import sys; sys.path.insert(0,'src/data_layer'); import history_store; [print(dict(d)) for d in history_store.get_db().ingestion_log.find({}, {'_id':0,'checked_at':1,'source':1,'status':1,'inserted':1,'unchanged':1}, sort=[('id',-1)], limit=3)]"

# One-time: create MongoDB indexes + backfill version:1 on pre-migration docs
.venv\Scripts\python.exe scripts\init_mongodb_indexes.py

# One-time: rename plan-alias collections (daily_prices/monthly_balances/ingestion_logs)
# to the canonical schema names if your dump used them
.venv\Scripts\python.exe scripts\align_collection_names.py

# One-time: rebuild counters from existing maxima (run after a restore)
.venv\Scripts\python.exe scripts\bootstrap_counters.py

# One-time: rebuild every mapped collection from the retained SQLite backup
# (destructive to MongoDB content; guarded by --yes)
.venv\Scripts\python.exe scripts\restore_from_sqlite_backup.py --yes

# One-time: compare retained SQLite backup with the MongoDB store (read-only parity report)
.venv\Scripts\python.exe scripts\verify_migration.py

# One-time: regenerate the seed model-ready CSV from the retained SQLite backup
.venv\Scripts\python.exe scripts\export_observations_csv.py

# Recurring: confidence-reliability report (displayed score buckets vs realized
# +/-5% band hit-rates over persisted Graph 1/2 price forecasts; read-only)
.venv\Scripts\python.exe scripts\check_confidence_reliability.py

# Avaghana static dataset (Graph 1 second source): survey the CSVs (read-only) or
# replace both collections after a newer dataset + forecast arrives (then restart the backend)
.venv\Scripts\python.exe scripts\import_avaghana.py
.venv\Scripts\python.exe scripts\import_avaghana.py --yes

# Full offline test suite (runs against the throwaway onion_forecasting_test MongoDB DB; expect 91 passed)
.venv\Scripts\python.exe -m pytest -q
```

## 5. MongoDB backup & monitoring

```powershell
# Full logical backup (install MongoDB Database Tools; one folder per date)
mongodump --uri "<MONGO_URI from config\.env>" --db onion_forecasting --out data\backups\%DATE:~10,4%-%DATE:~4,2%-%DATE:~7,2%

# Restore into the live DB (after a failure) — drop first to avoid duplicates
mongorestore --uri "<MONGO_URI>" --db onion_forecasting --drop data\backups\<date>\onion_forecasting
```

- Enable **Atlas automated backups** (Continuous Backup / or scheduled snapshots on M0+: manual trigger via UI) as the primary recovery path; `mongodump` is the offline second copy.
- Slow-query profiling for diagnostics (temporary, increases write overhead while on):
  `mongosh "<MONGO_URI>" --eval "db.getSiblingDB('onion_forecasting').setProfilingLevel(1, { slowms: 250 })"`
- The pre-migration SQLite file is retained at `data\onion_forecasting_v4.sqlite3` (plus `.bak` copy) until one week of stable MongoDB operation; only then archive/remove it.

Other audit locations: `data\corrections_log.csv` (value corrections), `data\snapshots\`
(raw responses, newest 30 kept), `data\pull_upag_dash.lock` (overlap guard — safe to
delete if a run crashed and left a stale lock).

## 6. From-scratch setup (new PC, or .venv deleted)

```powershell
py -3.11 -m venv .venv
.venv\Scripts\python.exe -m pip install --no-cache-dir -r requirements.txt
Copy-Item config\.env.example config\.env   # then set MONGO_URI, JWT_SECRET_KEY, INGESTION_API_KEY
.venv\Scripts\python.exe scripts\create_user.py add alice   # first login account (JWT logins)
.venv\Scripts\python.exe -m pytest -q                        # expect 128 passed
.venv\Scripts\python.exe src\data_layer\pull_upag_dash.py --dry-run --json  # sanity check
schtasks /delete /tn "OnionUPAgDash6h" /f                    # one-time: drop the legacy task (if any)
.venv\Scripts\python.exe src\api\backend.py                  # start API (in-process schedule included)
```

`requirements.txt` includes `torch` and `chronos-forecasting` — needed by the forecasting
API; the first model use downloads the Chronos-2 weights.

## 7. Troubleshooting quick map

| Symptom | Check |
|---|---|
| API call returns 401 | Add `Authorization: Bearer <access_token>` from `POST /api/auth/login` (log in via `scripts/api_login.py`); an expired token returns 401 — refresh or re-login. A disabled/removed account also 401s: check `scripts\create_user.py list` (a missing `JWT_SECRET_KEY` makes the API return 503 for /api/* routes) |
| Schedule not firing | Is the **API running** (the schedule lives inside it)? Is `config\.env` set to `UPAG_DASH_ENABLED=1`? Did the startup log say "started in-process"? Running more than one API process/replica causes duplicate runs — keep exactly one. On Vercel/serverless the schedule never starts by design |
| Scheduled task left behind (pre-migration machines) | Legacy `OnionUPAgDash6h` task double-fires against the API — remove it: `schtasks /delete /tn "OnionUPAgDash6h" /f` |
| `inserted=0` but data is missing | Check the run's `window_mode`/`window` and `upag_dash_ingestion_state`; dates already `filled` are skipped. For older gaps use `--recovery` or `--days N` |
| One state failed, others ok | Per-state isolation is by design — see the per-state `error` in `--json` output and `ingestion_log` rows with `status='error'` |
| Source changed column names/UOMs | Pipeline fails loudly (never guesses); inspect the newest snapshot in `data\snapshots\` |
| Value was wrong, now source fixed it | Automatic: next run applies it as a correction + logs to `data\corrections_log.csv` |
