import csv
import json
import os
import warnings

import numpy as np
from scipy import signal

warnings.filterwarnings("ignore", message="Badly conditioned")


def read_csv_rows(path):
    with open(path, "r", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def to_float(value):
    if value is None or value == "":
        return np.nan
    try:
        return float(value)
    except (TypeError, ValueError):
        return np.nan


def extract_best_track(rows, track_id=None, cam_id=None):
    groups = {}
    for row in rows:
        try:
            tid = int(float(row.get("track_id", "")))
        except (TypeError, ValueError):
            continue
        if cam_id is not None and str(row.get("cam_id")) != str(cam_id):
            continue
        key = (str(row.get("cam_id", "")), tid)
        groups.setdefault(key, []).append(row)

    if not groups:
        raise ValueError("No valid track_id rows found")

    if track_id is not None:
        matches = [k for k in groups if k[1] == int(track_id)]
        if not matches:
            raise ValueError(f"track_id {track_id} not found")
        key = matches[0]
    else:
        key = max(groups, key=lambda k: len(groups[k]))

    selected = sorted(groups[key], key=lambda r: to_float(r.get("t_epoch")))
    t = np.array([to_float(r.get("t_epoch")) for r in selected], dtype=float)
    valid = np.isfinite(t)
    t = t[valid]
    selected = [r for r, ok in zip(selected, valid) if ok]
    return key, t, selected


def choose_speed_column(rows):
    for column in ("v_raw_kmh", "v_raw_px_s"):
        values = [to_float(r.get(column)) for r in rows]
        if np.isfinite(values).sum() >= 3:
            return column
    raise ValueError("No usable v_raw_kmh or v_raw_px_s values")


def sampling_stats(t):
    t = np.asarray(t, dtype=float)
    dt = np.diff(t)
    dt = dt[np.isfinite(dt) & (dt > 0)]
    if dt.size == 0:
        return {
            "n_samples": int(t.size), "duration_s": 0.0, "fs_eff_hz": 0.0,
            "dt_mean_s": 0.0, "dt_std_s": 0.0, "dt_median_s": 0.0,
            "jitter_cv": 0.0, "dropout_pct": 0.0, "dt_max_s": 0.0, "dt_min_s": 0.0,
        }
    median_dt = float(np.median(dt))
    return {
        "n_samples": int(t.size),
        "duration_s": float(t[-1] - t[0]),
        "fs_eff_hz": float(1.0 / np.mean(dt)),
        "dt_mean_s": float(np.mean(dt)),
        "dt_std_s": float(np.std(dt)),
        "dt_median_s": median_dt,
        "jitter_cv": float(np.std(dt) / np.mean(dt)) if np.mean(dt) > 0 else 0.0,
        "dropout_pct": float(np.mean(dt > 1.5 * median_dt) * 100.0),
        "dt_max_s": float(np.max(dt)),
        "dt_min_s": float(np.min(dt)),
    }


def resample_uniform(t, x, fs=None):
    t = np.asarray(t, dtype=float)
    x = np.asarray(x, dtype=float)
    valid = np.isfinite(t) & np.isfinite(x)
    t = t[valid]
    x = x[valid]
    if t.size < 3:
        raise ValueError("Not enough samples to resample")
    order = np.argsort(t)
    t = t[order]
    x = x[order]
    unique_t, unique_idx = np.unique(t, return_index=True)
    t = unique_t
    x = x[unique_idx]
    if fs is None:
        dt = np.diff(t)
        dt = dt[dt > 0]
        if dt.size == 0:
            raise ValueError("Invalid timestamps")
        fs = 1.0 / float(np.median(dt))
    fs = float(fs)
    tu = np.arange(t[0], t[-1], 1.0 / fs)
    xu = np.interp(tu, t, x)
    return tu, xu, fs


def _causal_savgol(window_length=11, polyorder=2):
    window_length = int(window_length)
    if window_length % 2 == 0:
        window_length += 1
    coeffs = signal.savgol_coeffs(window_length, polyorder)
    return coeffs[::-1], [1.0]


def build_filters(fs, cutoff_hz=1.0, include_savgol=True):
    filters = {
        "MA M=5": (np.ones(5) / 5.0, [1.0]),
        "EMA a=0.8": ([1.0 - 0.8], [1.0, -0.8]),
        "FIR Hamming N=21": (signal.firwin(21, cutoff_hz, window="hamming", fs=fs), [1.0]),
        "Butterworth ord2": signal.butter(2, cutoff_hz, btype="low", fs=fs),
    }
    if include_savgol:
        filters["SG causal N=11"] = _causal_savgol(11, 2)
    return filters


def filter_metrics(x, y, fs, gt=None, b=None, a=None, cutoff_hz=None):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    n = min(x.size, y.size)
    x = x[:n]
    y = y[:n]
    valid = np.isfinite(x) & np.isfinite(y)
    x = x[valid]
    y = y[valid]

    out = {
        "n_samples": int(x.size),
        "var_raw": float(np.var(x)) if x.size else 0.0,
        "var_filtered": float(np.var(y)) if y.size else 0.0,
        "var_ratio": float(np.var(y) / np.var(x)) if x.size and np.var(x) > 0 else 0.0,
        "roughness_ratio": 0.0,
        "rmse": None,
        "mae": None,
        "delay_samples": None,
        "delay_s": None,
    }

    if x.size > 2:
        dx = np.diff(x)
        dy = np.diff(y)
        if np.std(dx) > 0:
            out["roughness_ratio"] = float(np.std(dy) / np.std(dx))

    if gt is not None and np.isfinite(gt).sum() >= 3:
        gt = np.asarray(gt, dtype=float)[:n][valid]
        ok = np.isfinite(gt)
        if ok.sum() >= 3:
            err = y[ok] - gt[ok]
            out["rmse"] = float(np.sqrt(np.mean(err ** 2)))
            out["mae"] = float(np.mean(np.abs(err)))

    if x.size > 3 and np.std(x) > 0 and np.std(y) > 0:
        xc = signal.correlate(y - np.mean(y), x - np.mean(x), mode="full")
        lags = signal.correlation_lags(y.size, x.size, mode="full")
        lag = float(lags[int(np.argmax(xc))])
        out["delay_samples"] = lag
        out["delay_s"] = lag / float(fs)

    if cutoff_hz is not None and b is not None and a is not None and x.size > 3:
        w, h = signal.freqz(b, a, worN=2048, fs=fs)
        mag_db = 20.0 * np.log10(np.maximum(np.abs(h), 1e-12))
        pass_mask = w <= cutoff_hz * 0.8
        stop_mask = w >= cutoff_hz * 2.0
        if pass_mask.any():
            out["passband_ripple_db"] = float(np.max(mag_db[pass_mask]) - np.min(mag_db[pass_mask]))
        if stop_mask.any():
            out["stopband_atten_db"] = float(-np.max(mag_db[stop_mask]))

    return out


def stability(b, a):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        z, p, _ = signal.tf2zpk(b, a)
    return {
        "zeros": z,
        "poles": p,
        "stable": bool(np.all(np.abs(p) < 1.0)),
        "max_pole_magnitude": float(np.max(np.abs(p))) if p.size else 0.0,
    }


def save_json(path, data):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, default=str)


def write_metrics_csv(path, metrics):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    fields = ["filter", "stable", "max_pole_magnitude", "var_raw", "var_filtered",
              "var_ratio", "roughness_ratio", "rmse", "mae", "delay_samples", "delay_s",
              "passband_ripple_db", "stopband_atten_db"]
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for name, row in metrics.items():
            item = {"filter": name}
            item.update({k: row.get(k) for k in fields if k != "filter"})
            w.writerow(item)
