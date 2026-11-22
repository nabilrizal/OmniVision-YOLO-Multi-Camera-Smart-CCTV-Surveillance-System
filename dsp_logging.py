import csv
import os
import re
import time

SPEED_FIELDS = [
    "t_epoch", "cam_id", "track_id", "cls", "cx_px", "cy_px",
    "dt_s", "d_px", "v_raw_px_s", "v_filt_px_s",
    "v_raw_kmh", "v_filt_kmh", "calibration",
]

TRAFFIC_FIELDS = [
    "t_epoch", "cam_id", "status", "raw_status", "vehicle_count",
    "avg_speed_kmh", "avg_speed_px_s", "speed_unit",
    "candidate_status", "candidate_age_s",
]


def _safe_name(value):
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", str(value))[:64]


class _CSVLogger:
    def __init__(self, prefix, cam_id, fields, out_dir):
        os.makedirs(out_dir, exist_ok=True)
        stamp = time.strftime("%Y%m%d_%H%M%S")
        name = f"{prefix}_{_safe_name(cam_id)}_{stamp}.csv"
        self.path = os.path.join(out_dir, name)
        self._fields = fields
        self._f = open(self.path, "w", newline="", encoding="utf-8")
        self._w = csv.writer(self._f)
        self._w.writerow(fields)
        self._n = 0

    def log(self, row):
        self._w.writerow(row)
        self._n += 1
        if self._n % 50 == 0:
            self._f.flush()

    def log_many(self, rows):
        for row in rows:
            self.log(row)

    def close(self):
        try:
            self._f.flush()
            self._f.close()
        except Exception:
            pass


class SpeedLogger(_CSVLogger):
    def __init__(self, cam_id, out_dir):
        super().__init__("log_speed", cam_id, SPEED_FIELDS, out_dir)


class TrafficLogger(_CSVLogger):
    def __init__(self, cam_id, out_dir):
        super().__init__("log_traffic", cam_id, TRAFFIC_FIELDS, out_dir)
