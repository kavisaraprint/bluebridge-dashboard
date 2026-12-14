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


FULL_HISTORY_H = 6   # from this many hours of data the result equals the full model (measured on NOAA data)


def latest_features(hourly):
    """Features for the newest hour, plus how many hours of data stand behind them.

    Full mode (as before): the whole 7 h window is usable (gaps of up to 3 h are filled).
    Limited mode: otherwise use only the newest unbroken run of hours and copy its oldest hour backwards.
    No data in the current hour means no forecast at all."""
    window = hourly.iloc[-F.WINDOW_HOURS:]
    if len(window) < F.WINDOW_HOURS or pd.isna(window["hs"].iloc[-1]) or pd.isna(window["tp"].iloc[-1]):
        return None, 0
    filled = window.interpolate(limit=F.MAX_GAP_H, limit_area="inside")
    if window["hs"].notna().sum() >= F.MIN_VALID_HOURS and not filled.isna().any(axis=None):
        return F.build_features(filled).iloc[[-1]], F.WINDOW_HOURS
    ok = (window["hs"].notna() & window["tp"].notna()).tolist()
    run = 0
    for v in reversed(ok):
        if not v:
            break
        run += 1
    limited = window.copy()
    limited.iloc[:len(limited) - run] = window.iloc[len(limited) - run].values   # older hours: copy the oldest real hour
    row = F.build_features(limited).iloc[[-1]]
    return (None if row.isna().any(axis=None) else row), run


def print_explanation(hourly, row, history_h, model_dir):
    """Print what went into the model and which inputs it relies on (log only, nothing is saved).

    The weights are the model's GLOBAL feature importance (how much each input is used across all its trees
    in training). They are not a per-forecast explanation and say nothing about accuracy."""
    print("=" * 66)
    print("AI INPUT -> WEIGHT -> ANSWER   (data stands behind the forecast: %d of %d h)" % (history_h, F.WINDOW_HOURS))
    print("Hourly window (median of OK readings; nan = no data in that hour):")
    for ts, r in hourly.iterrows():
        print("  %s UTC   Hs %s m   Tp %s s" % (ts.strftime("%m-%d %H:%M"),
              "nan" if pd.isna(r["hs"]) else "%.2f" % r["hs"], "nan" if pd.isna(r["tp"]) else "%.1f" % r["tp"]))
    last_hs = float(row["hs_lag0"].iloc[0])
    for h in F.HORIZONS:
        bundle = joblib.load(os.path.join(model_dir, f"hs_model_{h}h.joblib"))
        model, names = bundle["model"], bundle["features"]
        value = float(model.predict(row[names])[0])
        imp = model.feature_importances_
        print("-" * 66)
        print("+%d h model (%s):" % (h, bundle["version"]))
        print("  %-10s %10s %9s   %s" % ("input", "value", "weight", ""))
        for i in sorted(range(len(names)), key=lambda k: -imp[k]):
            print("  %-10s %10.3f %8.1f%%   %s" % (names[i], float(row[names[i]].iloc[0]), imp[i] * 100, "#" * int(round(imp[i] * 40))))
        print("  ANSWER: Hs in %d h = %.3f m   (latest Hs now %.3f m, change %+.3f m)" % (h, max(value, 0.0), last_hs, max(value, 0.0) - last_hs))
    print("Weights = global importance from training, not a per-forecast explanation and not a measure of accuracy.")
    print("=" * 66)


def forecast(rows, model_dir=".", now=None, explain=False):
    if not rows:
        return []   # no OK readings at all in the fetched window (for example the buoy is off): no forecast
    hourly = F.hourly_from_readings(rows)
    if hourly.empty:
        return []
    # Anchor the window to the CLOCK, not to the last reading: the newest slot is the current hour, so old data
    # (for example a buoy that has been off for hours) can never be passed off as a current forecast. The older
    # slots come from the stored history, so a power cycle of the buoy does not restart anything.
    now = pd.Timestamp(now) if now is not None else pd.Timestamp.now(tz="UTC")
    end = now.floor("1h")
    hourly = hourly.reindex(pd.date_range(end=end, periods=F.WINDOW_HOURS, freq="1h"))
    row, history_h = latest_features(hourly)
    if row is None:
        return []
    if explain:
        try:
            print_explanation(hourly, row, history_h, model_dir)
        except Exception as err:   # the explanation is log-only: never let it stop the forecast
            print("explanation skipped:", err)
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
            "history_hours": history_h,
        })
    return out


def _post(cfg, items):
    body = json.dumps(items).encode("utf-8")
    req = urllib.request.Request(cfg["url"] + "/rest/v1/forecasts", data=body,
                                 headers=headers(cfg["key"]), method="POST")
    with urllib.request.urlopen(req, timeout=20) as resp:
        return resp.status


def save_forecasts(cfg, items):
    try:
        return _post(cfg, items)
    except urllib.error.HTTPError as err:
        text = err.read().decode("utf-8", errors="replace")
        if err.code == 400 and "history_hours" in text:
            print("column history_hours is missing in table forecasts: run add_history_hours.sql; saving without it")
            return _post(cfg, [{k: v for k, v in it.items() if k != "history_hours"} for it in items])
        print("HTTP", err.code, text[:500])
        raise


def main():
    cfg = load_config()
    try:
        items = forecast(fetch_readings(cfg, F.WINDOW_HOURS + 2), explain=True)
        if not items:
            print("no forecast: no valid readings in the current hour (buoy off or not sending)")
            return
        print(save_forecasts(cfg, items), items)
    except urllib.error.HTTPError as err:
        print("HTTP", err.code, err.read().decode("utf-8", errors="replace")[:500])
        raise SystemExit(1)


if __name__ == "__main__":
    main()
