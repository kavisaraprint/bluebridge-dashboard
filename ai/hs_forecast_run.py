import json
import os
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timedelta, timezone

import joblib
import pandas as pd

import hs_features as F

SECRETS_FILE = "bluebridge_secrets.json"
NODE_ID = "NODE_BB_04"


def load_config(path=SECRETS_FILE):
    env_url = os.environ.get("SUPABASE_URL", "").strip()
    env_key = os.environ.get("SUPABASE_KEY", "").strip()
    if env_url and env_key:
        return {"url": env_url.rstrip("/"), "key": env_key}
    with open(path, encoding="utf-8-sig") as f:
        cfg = json.load(f)
    return {"url": cfg["supabase_url"].rstrip("/"), "key": cfg["supabase_key"]}


def headers(key):
    h = {"apikey": key, "Content-Type": "application/json", "Prefer": "return=minimal"}
    if key.startswith("eyJ"):
        h["Authorization"] = "Bearer " + key
    return h


PAGE_ROWS = 1000   # Supabase returns at most 1000 rows per request, whatever "limit" says


def fetch_readings(cfg, hours):
    """All OK readings of the last `hours` hours, oldest first. Read page by page because of the 1000-row cap."""
    since = (datetime.now(timezone.utc) - timedelta(hours=hours)).strftime("%Y-%m-%dT%H:%M:%SZ")
    rows, offset = [], 0
    while True:
        query = urllib.parse.urlencode({
            "select": "pc_time_utc,hs_m,tp_s,wave_status",
            "wave_status": "eq.OK",
            "pc_time_utc": "gte." + since,
            "order": "pc_time_utc.asc",
            "limit": str(PAGE_ROWS),
            "offset": str(offset),
        })
        req = urllib.request.Request(cfg["url"] + "/rest/v1/readings?" + query, headers=headers(cfg["key"]))
        with urllib.request.urlopen(req, timeout=20) as resp:
            page = json.loads(resp.read().decode("utf-8"))
        rows.extend(page)
        if len(page) < PAGE_ROWS or offset >= 50 * PAGE_ROWS:   # last page (or a safety stop)
            return rows
        offset += PAGE_ROWS


def latest_features(hourly):
    window = hourly.iloc[-F.WINDOW_HOURS:]
    if len(window) < F.WINDOW_HOURS or window["hs"].notna().sum() < F.MIN_VALID_HOURS:
        return None
    window = window.interpolate(limit=F.MAX_GAP_H, limit_area="inside")
    feats = F.build_features(window)
    row = feats.iloc[[-1]]
    return None if row.isna().any(axis=None) else row


def forecast(rows, model_dir=".", now=None):
    hourly = F.hourly_from_readings(rows)
    if hourly.empty:
        return []
    # Anchor the window to the CLOCK, not to the last reading: the newest slot is the current hour, so old data
    # (for example a buoy that has been off for hours) can never be passed off as a current forecast. The older
    # slots come from the stored history, so a power cycle of the buoy does not restart anything.
    now = pd.Timestamp(now) if now is not None else pd.Timestamp.now(tz="UTC")
    end = now.floor("1h")
    hourly = hourly.reindex(pd.date_range(end=end, periods=F.WINDOW_HOURS, freq="1h"))
    row = latest_features(hourly)
    if row is None:
        return []
    issued = hourly.index[-1] + pd.Timedelta(hours=1)
    out = []
    for h in F.HORIZONS:
        bundle = joblib.load(os.path.join(model_dir, f"hs_model_{h}h.joblib"))
        value = float(bundle["model"].predict(row[bundle["features"]])[0])
        out.append({
            "issued_utc": issued.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "node_id": NODE_ID,
            "horizon_h": h,
            "hs_forecast_m": round(max(value, 0.0), 3),
            "model_version": bundle["version"],
        })
    return out


def save_forecasts(cfg, items):
    body = json.dumps(items).encode("utf-8")
    req = urllib.request.Request(cfg["url"] + "/rest/v1/forecasts", data=body,
                                 headers=headers(cfg["key"]), method="POST")
    with urllib.request.urlopen(req, timeout=20) as resp:
        return resp.status


def main():
    cfg = load_config()
    try:
        items = forecast(fetch_readings(cfg, F.WINDOW_HOURS + 2))
        if not items:
            print("not enough valid data")
            return
        print(save_forecasts(cfg, items), items)
    except urllib.error.HTTPError as err:
        print("HTTP", err.code, err.read().decode("utf-8", errors="replace")[:500])
        raise SystemExit(1)


if __name__ == "__main__":
    main()
