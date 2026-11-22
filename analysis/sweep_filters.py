import argparse
import json
import os

import numpy as np
from scipy import signal

from dsp_common import (
    extract_best_track, filter_metrics, read_csv_rows, resample_uniform,
    sampling_stats, save_json, stability, to_float, write_metrics_csv,
)


def ema_coeff(tau, fs):
    t = 1.0 / float(fs)
    tau = max(float(tau), 1e-3)
    return float(np.exp(-t / tau))


def build_sweep_filters(fs, cutoff_hz):
    filters = {}
    for m in (3, 5, 9):
        filters[f"MA M={m}"] = (np.ones(m) / m, [1.0], {"type": "ma", "M": m})
    for tau in (0.3, 0.5, 1.0):
        a = ema_coeff(tau, fs)
        filters[f"EMA tau={tau}s"] = ([1.0 - a], [1.0, -a], {"type": "ema", "tau_s": tau, "a": a})
    for n in (11, 21, 41):
        n = n if n % 2 == 1 else n + 1
        filters[f"FIR Hamming N={n}"] = (
            signal.firwin(n, cutoff_hz, window="hamming", fs=fs), [1.0],
            {"type": "fir", "N": n, "cutoff_hz": cutoff_hz},
        )
    for fc in (0.5, 1.0, 2.0):
        if fc >= fs / 2.0:
            continue
        b, a = signal.butter(2, fc, btype="low", fs=fs)
        filters[f"Butterworth fc={fc}Hz"] = (b, a, {"type": "butterworth", "order": 2, "fc_hz": fc})
    sg_window = 11
    coeffs = signal.savgol_coeffs(sg_window, 2)[::-1]
    filters[f"Savitzky-Golay N={sg_window}"] = (
        coeffs, [1.0], {"type": "savgol", "window": sg_window, "polyorder": 2},
    )
    return filters


def main():
    parser = argparse.ArgumentParser(description="Sweep FIR/IIR parameters on one logged track.")
    parser.add_argument("csv_path")
    parser.add_argument("--track-id", type=int, default=None)
    parser.add_argument("--cam-id", default=None)
    parser.add_argument("--column", default=None)
    parser.add_argument("--fs", type=float, default=None)
    parser.add_argument("--cutoff", type=float, default=1.0)
    parser.add_argument("--gt-column", default=None)
    parser.add_argument("--outdir", default=os.path.join(os.path.dirname(__file__), "output"))
    args = parser.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    rows = read_csv_rows(args.csv_path)
    key, t, selected = extract_best_track(rows, args.track_id, args.cam_id)
    cam_id, track_id = key

    column = args.column
    if column is None:
        for candidate in ("v_raw_kmh", "v_raw_px_s"):
            values = [to_float(r.get(candidate)) for r in selected]
            if np.isfinite(values).sum() >= 3:
                column = candidate
                break
    if column is None:
        raise SystemExit("No usable speed column")

    x_raw = np.array([to_float(r.get(column)) for r in selected], dtype=float)
    valid = np.isfinite(t) & np.isfinite(x_raw)
    t = t[valid]
    x_raw = x_raw[valid]
    selected = [r for r, ok in zip(selected, valid) if ok]

    fs = args.fs
    if fs is None:
        stats = sampling_stats(t)
        dt = np.diff(t)
        dt = dt[dt > 0]
        fs = 1.0 / float(np.median(dt)) if dt.size else 10.0
    tu, x, fs = resample_uniform(t, x_raw, fs)
    fs = float(fs)

    gt_column = args.gt_column
    if gt_column is None:
        gt_column = "v_gt_kmh" if column.endswith("_kmh") else "v_gt_px_s"
    gt_raw = np.array([to_float(r.get(gt_column)) for r in selected], dtype=float)
    gt = np.interp(tu, t, gt_raw) if np.isfinite(gt_raw).sum() >= 3 else None

    filters = build_sweep_filters(fs, args.cutoff)
    metrics = {}
    details = {}
    for name, (b, a, params) in filters.items():
        y = signal.lfilter(b, a, x)
        st = stability(b, a)
        row = filter_metrics(x, y, fs, gt=gt, b=b, a=a, cutoff_hz=args.cutoff)
        row["stable"] = st["stable"]
        row["max_pole_magnitude"] = st["max_pole_magnitude"]
        row["params"] = params
        metrics[name] = row
        details[name] = {"b": np.asarray(b).tolist(), "a": np.asarray(a).tolist(), "params": params,
                        "stable": st["stable"], "max_pole_magnitude": st["max_pole_magnitude"]}

    base = f"track_{track_id}_sweep"
    write_metrics_csv(os.path.join(args.outdir, f"filter_sweep_{base}.csv"), metrics)
    save_json(os.path.join(args.outdir, f"filter_sweep_{base}.json"), {
        "source_csv": os.path.abspath(args.csv_path),
        "cam_id": cam_id,
        "track_id": track_id,
        "speed_column": column,
        "uniform_fs_hz": fs,
        "cutoff_hz": args.cutoff,
        "levels": {
            "MA": [3, 5, 9],
            "EMA_tau_s": [0.3, 0.5, 1.0],
            "FIR_N": [11, 21, 41],
            "Butterworth_fc_hz": [0.5, 1.0, 2.0],
            "SavitzkyGolay_N": [11],
        },
        "metrics": metrics,
    })
    save_json(os.path.join(args.outdir, f"filter_details_{base}.json"), details)

    print(f"Track {track_id} (cam {cam_id}), fs={fs:.3f} Hz, cutoff={args.cutoff:.3f} Hz")
    print(f"Sweep levels: MA=3/5/9, EMA tau=0.3/0.5/1.0, FIR N=11/21/41, Butterworth fc=0.5/1/2")
    for name in sorted(metrics):
        row = metrics[name]
        print(f"{name:28s} stable={str(row['stable']):5s} var_ratio={row['var_ratio']:.3f} "
              f"delay={row['delay_s']:.3f}s rmse={row['rmse']}")


if __name__ == "__main__":
    main()
