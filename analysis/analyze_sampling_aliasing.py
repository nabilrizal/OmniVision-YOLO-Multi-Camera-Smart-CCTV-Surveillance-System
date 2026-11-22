import argparse
import csv
import json
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import signal

from dsp_common import (
    extract_best_track, read_csv_rows, resample_uniform, sampling_stats,
    save_json, to_float,
)

MODEL_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "models")


def aliasing_energy_ratio(t, x, fs_new):
    tu, xu, fsu = resample_uniform(t, x, None)
    fsu = min(fsu, 1e6)
    nyquist_new = fs_new / 2.0
    f, pxx = signal.welch(xu, fs=fsu, nperseg=min(256, max(8, len(xu) // 2)))
    total = float(np.trapezoid(pxx, f))
    above = float(np.trapezoid(pxx[f > nyquist_new], f[f > nyquist_new])) if np.any(f > nyquist_new) else 0.0
    return {
        "fs_original_hz": float(fsu),
        "fs_downsampled_hz": float(fs_new),
        "nyquist_downsampled_hz": float(nyquist_new),
        "energy_above_new_nyquist_ratio": float(above / total) if total > 0 else 0.0,
    }


def downsample_experiment(t, x, gt=None, factors=(2, 3, 5)):
    rows = []
    for factor in factors:
        idx = np.arange(0, len(t), factor)
        td = t[idx]
        xd = x[idx]
        if td.size < 3:
            continue
        fs_d = 1.0 / float(np.mean(np.diff(td))) if np.mean(np.diff(td)) > 0 else 0.0
        rmse = None
        if gt is not None:
            gtd = gt[idx]
            valid = np.isfinite(gtd)
            if valid.sum() >= 3:
                rmse = float(np.sqrt(np.mean((xd[valid] - gtd[valid]) ** 2)))
        alias = aliasing_energy_ratio(t, x, fs_d)
        rows.append({
            "downsample_factor": int(factor),
            "n_samples": int(td.size),
            "fs_effective_hz": float(fs_d),
            "rmse_vs_original_or_gt": rmse,
            "energy_above_new_nyquist_ratio": alias["energy_above_new_nyquist_ratio"],
        })
    return rows


def synthetic_aliasing(outdir, fs_high=50.0, fs_low=10.0):
    t_high = np.arange(0.0, 4.0, 1.0 / fs_high)
    x_high = np.sin(2 * np.pi * 1.0 * t_high) + 0.7 * np.sin(2 * np.pi * 12.0 * t_high)
    idx = np.arange(0, t_high.size, int(fs_high / fs_low))
    t_low = t_high[idx]
    x_low = x_high[idx]
    t_uniform_low = np.arange(0.0, t_high[-1], 1.0 / fs_low)
    x_reconstructed = np.interp(t_uniform_low, t_low, x_low)

    f_high, p_high = signal.welch(x_high, fs=fs_high, nperseg=min(256, len(x_high) // 2))
    f_low, p_low = signal.welch(x_low, fs=fs_low, nperseg=min(64, len(x_low) // 2))

    fig, axes = plt.subplots(2, 2, figsize=(11, 7))
    axes[0, 0].plot(t_high, x_high, label="original 50 Hz")
    axes[0, 0].set_title("Original high-rate signal")
    axes[0, 0].grid(True, alpha=0.3)
    axes[0, 1].plot(t_low, x_low, "o-", label="sampled 10 Hz")
    axes[0, 1].plot(t_uniform_low, x_reconstructed, label="reconstructed")
    axes[0, 1].set_title("Undersampling")
    axes[0, 1].legend(fontsize=8)
    axes[0, 1].grid(True, alpha=0.3)
    axes[1, 0].semilogy(f_high, p_high)
    axes[1, 0].axvline(fs_low / 2.0, color="red", linestyle="--", label="Nyquist 10 Hz")
    axes[1, 0].set_title("Spectrum original")
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)
    axes[1, 1].semilogy(f_low, p_low)
    axes[1, 1].set_title("Spectrum sampled (aliasing)")
    axes[1, 1].grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, "aliasing_synthetic.png"), dpi=150)
    plt.close(fig)

    return {
        "fs_high_hz": fs_high,
        "fs_low_hz": fs_low,
        "nyquist_low_hz": fs_low / 2.0,
        "original_components_hz": [1.0, 12.0],
        "aliased_component_note": "Komponen 12 Hz berada di atas Nyquist 5 Hz, sehingga muncul sebagai frekuensi palsu pada 10 Hz - 12 Hz = 2 Hz.",
    }


def run_video_detection(model_path, video_path, sample_every, max_frames):
    if not os.path.exists(video_path):
        return []
    try:
        from ultralytics import YOLO
        model = YOLO(model_path)
    except Exception as exc:
        return [{"error": str(exc)}]
    cap = cv2_import(video_path)
    if cap is None:
        return []
    total_frames = 0
    sampled_frames = 0
    total_dets_all = 0
    total_dets_sampled = 0
    confs_all = []
    confs_sampled = []
    frame_index = 0
    import cv2
    while total_frames < max_frames:
        ok, frame = cap.read()
        if not ok:
            break
        total_frames += 1
        r_all = model.predict(source=frame, verbose=False)
        n_all = len(r_all[0].boxes) if r_all and r_all[0].boxes is not None else 0
        total_dets_all += n_all
        if r_all and r_all[0].boxes is not None:
            confs_all.extend([float(c) for c in r_all[0].boxes.conf.cpu().numpy()])
        if frame_index % sample_every == 0:
            sampled_frames += 1
            r_s = model.predict(source=frame, verbose=False)
            n_s = len(r_s[0].boxes) if r_s and r_s[0].boxes is not None else 0
            total_dets_sampled += n_s
            if r_s and r_s[0].boxes is not None:
                confs_sampled.extend([float(c) for c in r_s[0].boxes.conf.cpu().numpy()])
        frame_index += 1
    cap.release()
    return [{
        "video": os.path.abspath(video_path),
        "max_frames": max_frames,
        "sample_every": sample_every,
        "frames_processed": total_frames,
        "frames_sampled": sampled_frames,
        "detections_all_frames": total_dets_all,
        "detections_sampled_frames": total_dets_sampled,
        "avg_detections_per_all_frame": total_dets_all / max(total_frames, 1),
        "avg_detections_per_sampled_frame": total_dets_sampled / max(sampled_frames, 1),
        "mean_confidence_all": float(np.mean(confs_all)) if confs_all else 0.0,
        "mean_confidence_sampled": float(np.mean(confs_sampled)) if confs_sampled else 0.0,
    }]


def cv2_import(video_path):
    import cv2
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return None
    return cap


def main():
    parser = argparse.ArgumentParser(description="Analyze sampling, aliasing, and frame-rate impact.")
    parser.add_argument("csv_path", nargs="?", default=None, help="Optional log_speed CSV")
    parser.add_argument("--track-id", type=int, default=None)
    parser.add_argument("--cam-id", default=None)
    parser.add_argument("--column", default=None)
    parser.add_argument("--outdir", default=os.path.join(os.path.dirname(__file__), "output"))
    parser.add_argument("--video", default=None, help="Optional video for frame-rate detection impact")
    parser.add_argument("--sample-every", type=int, default=5)
    parser.add_argument("--max-frames", type=int, default=120)
    parser.add_argument("--model", default=os.path.join(MODEL_DIR, "yolov8n.pt"))
    args = parser.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    result = {"sampling": None, "downsampling": None, "aliasing_synthetic": None, "video_detection": None}

    if args.csv_path:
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
        x = np.array([to_float(r.get(column)) for r in selected], dtype=float)
        valid = np.isfinite(t) & np.isfinite(x)
        t = t[valid]
        x = x[valid]
        selected = [r for r, ok in zip(selected, valid) if ok]
        gt_column = "v_gt_kmh" if column.endswith("_kmh") else "v_gt_px_s"
        gt_raw = np.array([to_float(r.get(gt_column)) for r in selected], dtype=float)
        gt = np.interp(t, t, gt_raw) if np.isfinite(gt_raw).sum() >= 3 else None

        stats = sampling_stats(t)
        result["sampling"] = {
            "source_csv": os.path.abspath(args.csv_path),
            "cam_id": cam_id,
            "track_id": track_id,
            "speed_column": column,
            "stats": stats,
        }
        result["downsampling"] = {
            "source_csv": os.path.abspath(args.csv_path),
            "cam_id": cam_id,
            "track_id": track_id,
            "speed_column": column,
            "experiments": downsample_experiment(t, x, gt=gt),
        }

        fig, ax = plt.subplots(figsize=(9, 4))
        ax.hist(np.diff(t), bins=30, color="steelblue", edgecolor="black")
        ax.axvline(np.median(np.diff(t)), color="red", linestyle="--", label="median dt")
        ax.set_xlabel("dt (s)")
        ax.set_ylabel("count")
        ax.set_title(f"Sampling interval distribution - track {track_id}")
        ax.grid(True, alpha=0.3)
        ax.legend()
        fig.tight_layout()
        fig.savefig(os.path.join(args.outdir, f"sampling_hist_track_{track_id}.png"), dpi=150)
        plt.close(fig)

    result["aliasing_synthetic"] = synthetic_aliasing(args.outdir)

    if args.video:
        result["video_detection"] = run_video_detection(
            args.model, args.video, args.sample_every, args.max_frames
        )

    save_json(os.path.join(args.outdir, "sampling_aliasing_summary.json"), result)

    if result["sampling"]:
        s = result["sampling"]["stats"]
        print(f"Sampling: fs_eff={s['fs_eff_hz']:.3f} Hz, jitter_cv={s['jitter_cv']:.3f}, dropout={s['dropout_pct']:.1f}%")
    if result["downsampling"]:
        for row in result["downsampling"]["experiments"]:
            print(f"downsample x{row['downsample_factor']}: fs={row['fs_effective_hz']:.3f} Hz, "
                  f"energy_above_nyquist={row['energy_above_new_nyquist_ratio']:.3f}, rmse={row['rmse_vs_original_or_gt']}")
    if result["video_detection"]:
        for row in result["video_detection"]:
            print(f"Video: all={row['detections_all_frames']} sampled={row['detections_sampled_frames']} "
                  f"avg_all={row['avg_detections_per_all_frame']:.2f} avg_sampled={row['avg_detections_per_sampled_frame']:.2f}")
    print(f"Outputs written to: {os.path.abspath(args.outdir)}")


if __name__ == "__main__":
    main()
