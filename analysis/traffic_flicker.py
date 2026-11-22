import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from dsp_common import read_csv_rows, save_json, to_float

STATUS_ORDER = {
    "Tidak Aktif": -1,
    "Lancar": 0,
    "Padat Lancar": 1,
    "Padat": 2,
    "Macet": 3,
    "Macet Total": 4,
}


def transition_stats(t, statuses):
    values = [STATUS_ORDER.get(s, np.nan) for s in statuses]
    values = np.array(values, dtype=float)
    valid = np.isfinite(values)
    t = np.asarray(t, dtype=float)[valid]
    values = values[valid]
    if t.size < 2:
        return {"n_samples": int(t.size), "duration_s": 0.0, "transitions": 0, "per_10min": 0.0, "reversals": 0}
    changes = np.flatnonzero(np.diff(values) != 0)
    duration = float(t[-1] - t[0])
    steps = np.diff(values)[changes]
    directions = np.sign(steps)
    reversals = int(np.sum(directions[1:] * directions[:-1] < 0)) if directions.size > 1 else 0
    per_10min = (changes.size / duration * 600.0) if duration > 0 else 0.0
    return {
        "n_samples": int(t.size),
        "duration_s": duration,
        "transitions": int(changes.size),
        "per_10min": float(per_10min),
        "reversals": int(reversals),
    }


def main():
    parser = argparse.ArgumentParser(description="Measure traffic-status flicker before/after debounce.")
    parser.add_argument("csv_path", help="Path to log_traffic_*.csv")
    parser.add_argument("--cam-id", default=None)
    parser.add_argument("--outdir", default=os.path.join(os.path.dirname(__file__), "output"))
    args = parser.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    rows = read_csv_rows(args.csv_path)
    if args.cam_id is not None:
        rows = [r for r in rows if str(r.get("cam_id")) == str(args.cam_id)]
    if not rows:
        raise SystemExit("No rows found")

    t = np.array([to_float(r.get("t_epoch")) for r in rows], dtype=float)
    valid = np.isfinite(t)
    t = t[valid]
    rows = [r for r, ok in zip(rows, valid) if ok]
    t = t - t[0]

    raw_status = [r.get("raw_status", "Tidak Aktif") for r in rows]
    debounced_status = [r.get("status", "Tidak Aktif") for r in rows]
    raw_stats = transition_stats(t, raw_status)
    debounced_stats = transition_stats(t, debounced_status)
    reduction = 0.0
    if raw_stats["per_10min"] > 0:
        reduction = 1.0 - debounced_stats["per_10min"] / raw_stats["per_10min"]

    result = {
        "source_csv": os.path.abspath(args.csv_path),
        "cam_id": args.cam_id,
        "raw": raw_stats,
        "debounced": debounced_stats,
        "flicker_reduction": float(reduction),
    }
    save_json(os.path.join(args.outdir, "traffic_flicker.json"), result)

    fig, ax = plt.subplots(figsize=(11, 3.8))
    ax.step(t, [STATUS_ORDER.get(s, -1) for s in raw_status], where="post", color="0.6", linewidth=1.0, label="raw")
    ax.step(t, [STATUS_ORDER.get(s, -1) for s in debounced_status], where="post", color="tab:blue", linewidth=1.4, label="debounced")
    ax.set_yticks(list(STATUS_ORDER.values()))
    ax.set_yticklabels(list(STATUS_ORDER.keys()))
    ax.set_xlabel("time (s)")
    ax.set_ylabel("status")
    ax.set_title("Traffic status: raw vs debounced")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(args.outdir, "traffic_flicker.png"), dpi=160)
    plt.close(fig)

    print(f"Raw transitions per 10 min: {raw_stats['per_10min']:.2f}")
    print(f"Debounced transitions per 10 min: {debounced_stats['per_10min']:.2f}")
    print(f"Flicker reduction: {reduction * 100:.1f}%")
    print(f"Outputs written to: {os.path.abspath(args.outdir)}")


if __name__ == "__main__":
    main()
