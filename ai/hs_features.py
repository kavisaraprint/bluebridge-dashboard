import numpy as np
import pandas as pd

LAG_HOURS = 6
HORIZONS = (1, 3)
MAX_GAP_H = 3
MIN_VALID_HOURS = 5
DIFF_MAX_H = 6
WINDOW_HOURS = max(LAG_HOURS, DIFF_MAX_H + 1)
HS_MAX_M = 15.0
TP_MAX_S = 30.0


def feature_names():
    names = [f"hs_lag{i}" for i in range(LAG_HOURS)]
    names += [f"tp_lag{i}" for i in range(LAG_HOURS)]
    names += ["hs_diff3", "hs_diff6", "hs_ma3"]
    return names


def clean_hourly(df):
    out = df[["hs", "tp"]].copy()
    out.loc[(out["hs"] < 0) | (out["hs"] > HS_MAX_M), "hs"] = np.nan
    out.loc[(out["tp"] <= 0) | (out["tp"] > TP_MAX_S), "tp"] = np.nan
    out = out.resample("1h").mean()
    return out.interpolate(limit=MAX_GAP_H, limit_area="inside")


def build_features(hourly):
    cols = {}
    for i in range(LAG_HOURS):
        cols[f"hs_lag{i}"] = hourly["hs"].shift(i)
        cols[f"tp_lag{i}"] = hourly["tp"].shift(i)
    feats = pd.DataFrame(cols, index=hourly.index)
    feats["hs_diff3"] = hourly["hs"] - hourly["hs"].shift(3)
    feats["hs_diff6"] = hourly["hs"] - hourly["hs"].shift(6)
    feats["hs_ma3"] = hourly["hs"].rolling(3).mean()
    return feats[feature_names()]


def build_dataset(hourly, horizon):
    feats = build_features(hourly)
    target = hourly["hs"].shift(-horizon).rename("target")
    data = pd.concat([feats, target], axis=1).dropna()
    return data.drop(columns="target"), data["target"]


def hourly_from_readings(rows):
    df = pd.DataFrame(rows)
    df["t"] = pd.to_datetime(df["pc_time_utc"], utc=True)
    df = df[df["wave_status"] == "OK"].dropna(subset=["hs_m", "tp_s"])
    df = df.set_index("t").sort_index()
    hourly = df[["hs_m", "tp_s"]].rename(columns={"hs_m": "hs", "tp_s": "tp"})
    return hourly.resample("1h").median()
