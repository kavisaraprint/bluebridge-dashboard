"""Send an e-mail when the sea condition or the AI forecast reaches the medium or high risk limit.

Runs on GitHub Actions (see alert.yml). Reads the same Supabase tables as the web page and sends one e-mail
per new or worse alert. The last sent state is kept in alert_state.json (restored and saved by the workflow cache),
so the same alert is not e-mailed again every run.

Secrets (GitHub > Settings > Secrets and variables > Actions): SUPABASE_URL, SUPABASE_KEY,
MAIL_USER (sender Gmail address), MAIL_APP_PASSWORD (Gmail app password), MAIL_TO (one or more fixed receiver addresses, comma separated; people who subscribe on the web page are added).
"""
import json
import os
import smtplib
import sys
import urllib.parse
import urllib.request
from datetime import datetime, timedelta, timezone
from email.message import EmailMessage

STATE_FILE = "alert_state.json"
SITE = "https://bluebridge-dashboard.vercel.app"
MODERATE_M = float(os.environ.get("ALERT_MODERATE_M", "1.25"))   # medium-risk limit (m)
ROUGH_M = float(os.environ.get("ALERT_ROUGH_M", "2.5"))          # high-risk limit (m)
READING_MAX_AGE_MIN = 20     # a wave reading older than this is not used for the sea-condition alert
FORECAST_MAX_AGE_H = 2.5     # a forecast older than this is not used


def level_of(hs):
    if hs >= ROUGH_M:
        return "high"
    if hs >= MODERATE_M:
        return "medium"
    return None


LEVEL_TEXT = {"medium": ("MEDIUM RISK", "เสี่ยงปานกลาง"), "high": ("HIGH RISK", "เสี่ยงสูง")}


def evaluate(reading, forecasts, now, want_sea=True, want_fc=True):
    """Return {key: (level, english text, thai text)} for the alerts that are active now."""
    out = {}
    if want_sea and reading and reading.get("wave_status") == "OK" and isinstance(reading.get("hs_m"), (int, float)):
        age = now - datetime.fromisoformat(reading["pc_time_utc"].replace("Z", "+00:00"))
        lvl = level_of(reading["hs_m"])
        if lvl and age <= timedelta(minutes=READING_MAX_AGE_MIN):
            en, th = LEVEL_TEXT[lvl]
            out["sea"] = (lvl, "Sea condition: %s, wave height %.2f m." % (en, reading["hs_m"]),
                          "สภาพทะเล: %s ความสูงคลื่น %.2f ม." % (th, reading["hs_m"]))
    if want_fc and forecasts:
        newest = max(f["issued_utc"] for f in forecasts)
        group = [f for f in forecasts if f["issued_utc"] == newest]
        created = datetime.fromisoformat(group[0]["created_at"].replace("Z", "+00:00"))
        if now - created <= timedelta(hours=FORECAST_MAX_AGE_H):
            best = None
            for f in group:
                v = f.get("hs_forecast_m")
                if isinstance(v, (int, float)) and v >= MODERATE_M and (best is None or v > best[1]):
                    best = (f["horizon_h"], v)
            if best:
                lvl = level_of(best[1])
                en, th = LEVEL_TEXT[lvl]
                out["fc"] = (lvl, "AI forecast: %.2f m in %d h (%s)." % (best[1], best[0], en),
                             "AI พยากรณ์: %.2f ม. ใน %d ชม. (%s)" % (best[1], best[0], th))
    return out


def to_send(active, state):
    """Alerts that are new or worse than the last e-mailed state."""
    rank = {"medium": 1, "high": 2}
    return {k: v for k, v in active.items() if rank[v[0]] > rank.get(state.get(k), 0)}


def new_state(active):
    return {k: v[0] for k, v in active.items()}


def get(url, key, path, params):
    h = {"apikey": key}
    if key.startswith("eyJ"):
        h["Authorization"] = "Bearer " + key
    req = urllib.request.Request(url + "/rest/v1/" + path + "?" + urllib.parse.urlencode(params), headers=h)
    with urllib.request.urlopen(req, timeout=20) as r:
        return json.loads(r.read().decode("utf-8"))


def build_body(items, token=None):
    lines = []
    for k, (lvl, en, th) in items.items():
        lines.append(th)
        lines.append(en)
        lines.append("")
    lines.append(SITE)
    if token:
        lines.append("")
        lines.append("ยกเลิกการรับแจ้งเตือน / Unsubscribe: %s/#unsubscribe=%s" % (SITE, token))
    return "\n".join(lines)


def send_mail(items, recipients):
    """recipients: list of (address, unsubscribe token or None). One message per recipient, one SMTP login."""
    with smtplib.SMTP_SSL("smtp.gmail.com", 465, timeout=30) as smtp:
        smtp.login(os.environ["MAIL_USER"], os.environ["MAIL_APP_PASSWORD"])
        for addr, token in recipients:
            msg = EmailMessage()
            msg["Subject"] = "BlueBridge alert / แจ้งเตือน BlueBridge"
            msg["From"] = os.environ["MAIL_USER"]
            msg["To"] = addr
            msg.set_content(build_body(items, token))
            try:
                smtp.send_message(msg)
            except smtplib.SMTPException as err:   # one bad address must not stop the others
                print("could not send to one recipient:", type(err).__name__)


def recipients_of(url, key):
    out = [(a.strip(), None) for a in os.environ.get("MAIL_TO", "").split(",") if a.strip()]   # fixed list (comma separated)
    try:
        subs = get(url, key, "subscribers", {"select": "email,token", "limit": "1000"})
        out += [(r["email"], r["token"]) for r in subs]
    except Exception as err:   # table not created yet: still e-mail the fixed list
        print("subscribers not read:", type(err).__name__)
    seen, uniq = set(), []
    for addr, tok in out:
        if addr.lower() not in seen:
            seen.add(addr.lower()); uniq.append((addr, tok))
    return uniq


def main():
    url, key = os.environ["SUPABASE_URL"].rstrip("/"), os.environ["SUPABASE_KEY"]
    now = datetime.now(timezone.utc)
    rd = get(url, key, "readings", {"select": "pc_time_utc,hs_m,wave_status", "wave_status": "eq.OK",
                                    "order": "pc_time_utc.desc", "limit": "1"})
    fc = get(url, key, "forecasts", {"select": "issued_utc,horizon_h,hs_forecast_m,created_at",
                                     "order": "issued_utc.desc,horizon_h.asc", "limit": "8"})
    active = evaluate(rd[0] if rd else None, fc, now)
    try:
        with open(STATE_FILE, encoding="utf-8") as f:
            state = json.load(f)
    except (OSError, ValueError):
        state = {}
    items = to_send(active, state)
    print("active:", {k: v[0] for k, v in active.items()}, "| already sent:", state, "| sending:", list(items))
    if items:
        recipients = recipients_of(url, key)
        send_mail(items, recipients)
        print("e-mail sent to", len(recipients), "recipient(s)")
    with open(STATE_FILE, "w", encoding="utf-8") as f:
        json.dump(new_state(active), f)


if __name__ == "__main__":
    sys.exit(main())
