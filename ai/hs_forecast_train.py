import argparse
import glob
import gzip
import io
import itertools
import json
import sys

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import hs_features as F

MISSING_CODES = (99.0, 999.0, 99.00, 9999.0)
MODEL_VERSION_SUFFIX = "v1"
RANGE_EDGES = [0.0, 2.0, 3.0, np.inf]
RANGE_LABELS = ["below_2m", "2_to_3m", "3m_and_above"]


def read_ndbc_file(path):
    opener = gzip.open if path.endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8", errors="replace") as f:
        lines = [ln for ln in f.read().splitlines() if ln.strip()]
    header = lines[0].lstrip("#").split()
    body = [ln for ln in lines[1:] if not ln.startswith("#")]
    df = pd.read_csv(io.StringIO("\n".join(body)), sep=r"\s+", names=header, engine="python")
    year_col = "YY" if "YY" in df.columns else "YYYY"
    year = df[year_col].astype(int)
    year = year.where(year > 100, year + np.where(year < 70, 2000, 1900))
    minute = df["mm"] if "mm" in df.columns else 0
    stamp = pd.to_datetime(dict(year=year, month=df["MM"], day=df["DD"], hour=df["hh"], minute=minute), utc=True)
    out = pd.DataFrame({"hs": df["WVHT"].astype(float).values, "tp": df["DPD"].astype(float).values}, index=pd.DatetimeIndex(stamp))
    return out.replace(list(MISSING_CODES), np.nan)


def load_ndbc(pattern):
    frames = [read_ndbc_file(p) for p in sorted(glob.glob(pattern))]
    if not frames:
        raise SystemExit("no input files")
    data = pd.concat(frames).sort_index()
    return data[~data.index.duplicated(keep="first")]


def chronological_split(X, y, train=0.6, val=0.2):
    n = len(X)
    i1, i2 = int(n * train), int(n * (train + val))
    return (X.iloc[:i1], y.iloc[:i1]), (X.iloc[i1:i2], y.iloc[i1:i2]), (X.iloc[i2:], y.iloc[i2:])


def metrics(y_true, y_pred, y_persist):
    err = y_pred - y_true
    mse = float(np.mean(err ** 2))
    mse_p = float(np.mean((y_persist - y_true) ** 2))
    r = float(np.corrcoef(y_true, y_pred)[0, 1]) if np.std(y_pred) > 0 else float("nan")
    return {
        "mae": float(np.mean(np.abs(err))),
        "rmse": float(np.sqrt(mse)),
        "r": r,
        "skill": float(1.0 - mse / mse_p) if mse_p > 0 else float("nan"),
    }


def tune_gbr(Xtr, ytr, Xva, yva):
    grid = itertools.product((100, 200), (0.05, 0.1), (2, 3))
    best, best_mae, best_params = None, float("inf"), None
    for n_est, lr, depth in grid:
        model = GradientBoostingRegressor(n_estimators=n_est, learning_rate=lr, max_depth=depth, random_state=0)
        model.fit(Xtr, ytr)
        mae = float(np.mean(np.abs(model.predict(Xva) - yva)))
        if mae < best_mae:
            best, best_mae = model, mae
            best_params = {"n_estimators": n_est, "learning_rate": lr, "max_depth": depth}
    return best, best_params


def range_report(y_true, y_pred):
    cuts = np.asarray(pd.cut(y_true, RANGE_EDGES, labels=RANGE_LABELS, right=False))
    out = {}
    for label in RANGE_LABELS:
        mask = cuts == label
        if mask.sum():
            out[label] = {"n": int(mask.sum()), "mae": float(np.mean(np.abs(y_pred[mask] - y_true[mask])))}
    return out


def run(pattern, outdir):
    hourly = F.clean_hourly(load_ndbc(pattern))
    report = {}
    for h in F.HORIZONS:
        X, y = F.build_dataset(hourly, h)
        (Xtr, ytr), (Xva, yva), (Xte, yte) = chronological_split(X, y)
        persist = Xte["hs_lag0"].values
        ridge = make_pipeline(StandardScaler(), Ridge(alpha=1.0)).fit(Xtr, ytr)
        gbr, gbr_params = tune_gbr(Xtr, ytr, Xva, yva)
        yt = yte.values
        val_mse = {
            "ridge": float(np.mean((ridge.predict(Xva) - yva.values) ** 2)),
            "gradient_boosting": float(np.mean((gbr.predict(Xva) - yva.values) ** 2)),
        }
        chosen = min(val_mse, key=val_mse.get)
        chosen_model = ridge if chosen == "ridge" else gbr
        version = f"hs-{'ridge' if chosen == 'ridge' else 'gbr'}-{MODEL_VERSION_SUFFIX}"
        report[f"+{h}h"] = {
            "persistence": metrics(yt, persist, persist),
            "ridge": metrics(yt, ridge.predict(Xte), persist),
            "gradient_boosting": metrics(yt, gbr.predict(Xte), persist),
            "selected_by_validation_mse": chosen,
            "validation_mse": val_mse,
            "gbr_params": gbr_params,
            "model_version": version,
            "mae_by_range_selected": range_report(yt, chosen_model.predict(Xte)),
            "mae_by_range_persistence": range_report(yt, persist),
            "n_train": len(Xtr), "n_val": len(Xva), "n_test": len(Xte),
            "train_period": [str(Xtr.index.min()), str(Xtr.index.max())],
            "val_period": [str(Xva.index.min()), str(Xva.index.max())],
            "test_period": [str(Xte.index.min()), str(Xte.index.max())],
        }
        joblib.dump({"model": chosen_model, "features": F.feature_names(), "version": version, "horizon_h": h},
                    f"{outdir}/hs_model_{h}h.joblib")
    with open(f"{outdir}/hs_eval_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    return report


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", default=".")
    args = ap.parse_args()
    print(json.dumps(run(args.data, args.out), indent=2))
