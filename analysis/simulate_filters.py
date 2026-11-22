import csv
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import signal

from dsp_common import (
    build_filters, filter_metrics, resample_uniform, sampling_stats,
    save_json, stability, write_metrics_csv,
)


def synthetic_truth(t):
    profile = 42.0
    profile += 12.0 * np.sin(2 * np.pi * 0.015 * t)
    profile += 6.0 * np.sin(2 * np.pi * 0.07 * t + 0.8)
    profile += np.where((t > 35) & (t < 55), -18.0, 0.0)
    profile += np.where((t > 75) & (t < 90), 10.0 * np.exp(-(t - 75) / 3.0), 0.0)
    return np.maximum(profile, 0.0)


def main():
    outdir = os.path.join(os.path.dirname(__file__), "output")
    os.makedirs(outdir, exist_ok=True)
    rng = np.random.default_rng(42)

    fs_true = 10.0
    duration = 120.0
    t_uniform = np.arange(0.0, duration, 1.0 / fs_true)
    v_gt_uniform = synthetic_truth(t_uniform)

    keep = rng.random(t_uniform.size) > 0.08
    keep[0] = True
    t_drop = t_uniform[keep]
    gt_drop = v_gt_uniform[keep]

    jitter = rng.normal(0.0, 0.012, size=t_drop.size)
    t = t_drop + jitter
    t = np.maximum.accumulate(t + 1e-6)

    ar = np.zeros(t.size)
    for i in range(1, t.size):
        ar[i] = 0.75 * ar[i - 1] + rng.normal(0.0, 2.0)
    spikes = np.where(rng.random(t.size) < 0.015, rng.normal(0.0, 18.0, size=t.size), 0.0)
    v_raw = v_gt_uniform[keep] + ar + spikes + rng.normal(0.0, 1.0, size=t.size)

    log_path = os.path.join(outdir, "synthetic_speed_log.csv")
    with open(log_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow([
            "t_epoch", "cam_id", "track_id", "cls", "cx_px", "cy_px",
            "dt_s", "d_px", "v_raw_px_s", "v_filt_px_s",
            "v_raw_kmh", "v_filt_kmh", "calibration", "v_gt_kmh",
        ])
        prev_t = None
        for i in range(t.size):
            dt = 0.0 if prev_t is None else t[i] - prev_t
            v_px = max(v_raw[i], 0.0) / 3.6 / 0.05
            w.writerow([
                f"{t[i]:.6f}", "sim", 1, "car", 640.0, 360.0,
                f"{dt:.6f}", f"{v_px * dt:.4f}", f"{v_px:.4f}", "",
                f"{v_raw[i]:.4f}", "", "synthetic", f"{v_gt_uniform[keep][i]:.4f}",
            ])
            prev_t = t[i]

    tu, x, fs = resample_uniform(t, v_raw, None)
    gt = np.interp(tu, t, v_gt_uniform[keep])
    stats = sampling_stats(t)
    filters = build_filters(fs, cutoff_hz=1.0)
    metrics = {}
    filtered = {}
    for name, (b, a) in filters.items():
        y = signal.lfilter(b, a, x)
        filtered[name] = y
        st = stability(b, a)
        row = filter_metrics(x, y, fs, gt=gt, b=b, a=a, cutoff_hz=1.0)
        row["stable"] = st["stable"]
        row["max_pole_magnitude"] = st["max_pole_magnitude"]
        metrics[name] = row

    save_json(os.path.join(outdir, "synthetic_sampling.json"), {
        "uniform_fs_hz": fs,
        "nyquist_hz": fs / 2.0,
        "sampling": stats,
    })
    write_metrics_csv(os.path.join(outdir, "synthetic_filter_metrics.csv"), metrics)

    fig, ax = plt.subplots(figsize=(11, 5))
    ax.plot(tu, gt, "k--", linewidth=1.0, alpha=0.8, label="ground truth")
    ax.plot(tu, x, color="0.45", linewidth=0.9, alpha=0.6, label="raw")
    for name, y in filtered.items():
        ax.plot(tu, y, linewidth=1.2, label=name)
    ax.set_xlabel("time (s)")
    ax.set_ylabel("speed (km/h)")
    ax.set_title("Synthetic speed signal: raw vs filtered")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8, ncol=2)
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, "synthetic_filters.png"), dpi=160)
    plt.close(fig)

    traffic_path = os.path.join(outdir, "synthetic_traffic_log.csv")
    rng2 = np.random.default_rng(7)
    statuses = ["Lancar", "Padat Lancar", "Padat", "Macet", "Macet Total"]
    debounced = "Lancar"
    with open(traffic_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow([
            "t_epoch", "cam_id", "status", "raw_status", "vehicle_count",
            "avg_speed_kmh", "avg_speed_px_s", "speed_unit", "candidate_status", "candidate_age_s",
        ])
        for i in range(300):
            raw = str(rng2.choice(statuses))
            if i % 20 == 0:
                debounced = raw
            w.writerow([
                f"{1000.0 + i:.6f}", "sim", debounced, raw, int(rng2.integers(5, 45)),
                round(float(rng2.uniform(5, 60)), 2), 0.0, "kmh", debounced, float(i % 20),
            ])
    print(f"Synthetic traffic log: {traffic_path}")

    print(f"Synthetic log: {log_path}")
    print(f"fs_eff={stats['fs_eff_hz']:.3f} Hz, jitter_cv={stats['jitter_cv']:.3f}, dropout={stats['dropout_pct']:.1f}%")
    for name, row in metrics.items():
        print(f"{name:18s} rmse={row['rmse']:.3f} mae={row['mae']:.3f} var_ratio={row['var_ratio']:.3f} delay={row['delay_s']:.3f}s")


if __name__ == "__main__":
    main()
