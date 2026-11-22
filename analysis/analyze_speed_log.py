import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import signal

from dsp_common import (
    build_filters, choose_speed_column, extract_best_track, filter_metrics,
    read_csv_rows, resample_uniform, sampling_stats, save_json, stability,
    to_float, write_metrics_csv,
)


def main():
    parser = argparse.ArgumentParser(description="Analyze logged speed signal and compare FIR/IIR filters.")
    parser.add_argument("csv_path", help="Path to log_speed_*.csv")
    parser.add_argument("--track-id", type=int, default=None)
    parser.add_argument("--cam-id", default=None)
    parser.add_argument("--column", default=None, help="Speed column: v_raw_kmh or v_raw_px_s")
    parser.add_argument("--fs", type=float, default=None, help="Uniform resampling rate (Hz)")
    parser.add_argument("--cutoff", type=float, default=1.0, help="Low-pass cutoff (Hz)")
    parser.add_argument("--gt-column", default=None, help="Ground-truth column; defaults to v_gt_kmh or v_gt_px_s")
    parser.add_argument("--outdir", default=os.path.join(os.path.dirname(__file__), "output"))
    args = parser.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    rows = read_csv_rows(args.csv_path)
    key, t, selected = extract_best_track(rows, args.track_id, args.cam_id)
    cam_id, track_id = key

    column = args.column or choose_speed_column(selected)
    x_raw = np.array([to_float(r.get(column)) for r in selected], dtype=float)
    valid = np.isfinite(t) & np.isfinite(x_raw)
    t = t[valid]
    x_raw = x_raw[valid]
    selected = [r for r, ok in zip(selected, valid) if ok]

    stats = sampling_stats(t)
    tu, x, fs = resample_uniform(t, x_raw, args.fs)
    fs = float(fs)
    nyquist = fs / 2.0

    gt = None
    gt_column = args.gt_column
    if gt_column is None:
        gt_column = "v_gt_kmh" if column.endswith("_kmh") else "v_gt_px_s"
    gt_raw = np.array([to_float(r.get(gt_column)) for r in selected], dtype=float)
    if np.isfinite(gt_raw).sum() >= 3:
        gt = np.interp(tu, t, gt_raw)

    filters = build_filters(fs, cutoff_hz=args.cutoff)
    metrics = {}
    filtered = {}
    details = {}

    for name, (b, a) in filters.items():
        y = signal.lfilter(b, a, x)
        filtered[name] = y
        st = stability(b, a)
        row = filter_metrics(x, y, fs, gt=gt, b=b, a=a, cutoff_hz=args.cutoff)
        row["stable"] = st["stable"]
        row["max_pole_magnitude"] = st["max_pole_magnitude"]
        metrics[name] = row
        details[name] = {
            "b": np.asarray(b, dtype=float).tolist(),
            "a": np.asarray(a, dtype=float).tolist(),
            "zeros": st["zeros"].tolist(),
            "poles": st["poles"].tolist(),
            "stable": st["stable"],
            "max_pole_magnitude": st["max_pole_magnitude"],
        }

    f_welch, pxx = signal.welch(x, fs=fs, nperseg=min(256, max(8, len(x) // 2)))
    x_detrend = x - np.mean(x)
    f_fft = np.fft.rfftfreq(x_detrend.size, d=1.0 / fs)
    mag_fft = np.abs(np.fft.rfft(x_detrend)) / max(x_detrend.size, 1)

    base = f"track_{track_id}"
    np.savetxt(
        os.path.join(args.outdir, f"spectrum_{base}.csv"),
        np.column_stack([f_welch, pxx]),
        delimiter=",", header="freq_hz,psd_welch", comments=""
    )
    with open(os.path.join(args.outdir, f"spectrum_fft_{base}.csv"), "w", encoding="utf-8") as f:
        f.write("freq_hz,magnitude\n")
        for freq, mag in zip(f_fft, mag_fft):
            f.write(f"{freq:.8f},{mag:.8f}\n")

    save_json(os.path.join(args.outdir, f"sampling_{base}.json"), {
        "source_csv": os.path.abspath(args.csv_path),
        "cam_id": cam_id,
        "track_id": track_id,
        "speed_column": column,
        "uniform_fs_hz": fs,
        "nyquist_hz": nyquist,
        "sampling": stats,
    })
    save_json(os.path.join(args.outdir, f"filter_details_{base}.json"), {
        "cutoff_hz": args.cutoff,
        "filters": details,
    })
    write_metrics_csv(os.path.join(args.outdir, f"filter_metrics_{base}.csv"), metrics)

    fig, ax = plt.subplots(figsize=(11, 5))
    ax.plot(tu, x, color="black", linewidth=1.0, alpha=0.55, label="raw")
    for name, y in filtered.items():
        ax.plot(tu, y, linewidth=1.2, label=name)
    if gt is not None:
        ax.plot(tu, gt, "k--", linewidth=1.0, alpha=0.7, label="ground truth")
    ax.set_xlabel("time (s)")
    ax.set_ylabel(column)
    ax.set_title(f"Speed signal and filters - track {track_id} ({cam_id})")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8, ncol=2)
    fig.tight_layout()
    fig.savefig(os.path.join(args.outdir, f"speed_filters_{base}.png"), dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.semilogy(f_welch, pxx)
    ax.axvline(nyquist, color="red", linestyle="--", linewidth=1.0, label="Nyquist")
    ax.axvline(args.cutoff, color="orange", linestyle="--", linewidth=1.0, label="cutoff")
    ax.set_xlabel("frequency (Hz)")
    ax.set_ylabel("PSD")
    ax.set_title("Welch spectrum of raw speed")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(args.outdir, f"spectrum_{base}.png"), dpi=160)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for name, (b, a) in filters.items():
        w, h = signal.freqz(b, a, worN=2048, fs=fs)
        axes[0].plot(w, 20 * np.log10(np.maximum(np.abs(h), 1e-12)), label=name)
        z, p, _ = signal.tf2zpk(b, a)
        axes[1].scatter(np.real(z), np.imag(z), marker="o", s=18, label=f"{name} zeros")
        axes[1].scatter(np.real(p), np.imag(p), marker="x", s=24, label=f"{name} poles")
    theta = np.linspace(0, 2 * np.pi, 400)
    axes[1].plot(np.cos(theta), np.sin(theta), "k--", linewidth=0.8)
    axes[0].axvline(args.cutoff, color="orange", linestyle="--", linewidth=1.0)
    axes[0].set_xlabel("frequency (Hz)")
    axes[0].set_ylabel("magnitude (dB)")
    axes[0].set_title("Frequency response")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(fontsize=7)
    axes[1].set_aspect("equal", adjustable="box")
    axes[1].set_xlabel("Re(z)")
    axes[1].set_ylabel("Im(z)")
    axes[1].set_title("Pole-zero map")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(fontsize=6)
    fig.tight_layout()
    fig.savefig(os.path.join(args.outdir, f"filter_design_{base}.png"), dpi=160)
    plt.close(fig)

    print(f"Track: {track_id} (cam {cam_id}), rows={len(selected)}, column={column}")
    print(f"Sampling: fs_eff={stats['fs_eff_hz']:.3f} Hz, jitter_cv={stats['jitter_cv']:.3f}, dropout={stats['dropout_pct']:.1f}%")
    print(f"Uniform grid: fs={fs:.3f} Hz, Nyquist={nyquist:.3f} Hz, cutoff={args.cutoff:.3f} Hz")
    print(f"Outputs written to: {os.path.abspath(args.outdir)}")
    for name, row in metrics.items():
        print(f"{name:18s} stable={str(row['stable']):5s} var_ratio={row['var_ratio']:.3f} delay={row['delay_s']:.3f}s rmse={row['rmse']}")


if __name__ == "__main__":
    main()
