"""
==============================================================
  Real-Time CCTV Object Tracking
  Source  : ZoneMinder MJPEG Stream (Sukoharjo)
  Model   : YOLOv8m + ByteTrack
  Display : OpenCV window dengan overlay info
==============================================================

Fitur:
  - Koneksi ke MJPEG stream ZoneMinder
  - Auto-reconnect jika stream putus
  - Object detection + tracking dengan ID persisten (ByteTrack)
  - FPS counter real-time
  - Tampilkan jumlah objek per kelas
  - Simpan video rekaman (opsional)
  - Keyboard controls: Q=quit, S=screenshot, R=toggle rekam, P=pause

Requirement:
  pip install ultralytics opencv-python numpy
"""

# ─────────────────────────────────────────────
#  IMPORTS
# ─────────────────────────────────────────────
import cv2
import time
import logging
import sys
import os
import json
import numpy as np
from pathlib import Path
from datetime import datetime
from collections import defaultdict, deque

from ultralytics import YOLO


# ══════════════════════════════════════════════
#  KONFIGURASI
# ══════════════════════════════════════════════
CFG = {
    # ── Stream ─────────────────────────────────
    "stream_url"    : (
        "https://zmcctv.sukoharjokab.go.id/zm/cgi-bin/nph-zms"
        "?mode=jpeg&monitor=75&scale=100&maxfps=15&buffer=1000"
        "&user=user&pass=user"
    ),

    # ── Model ──────────────────────────────────
    "model"         : "yolov8n.pt",                # Model deteksi (PyTorch, RTX 3050 CUDA)
    "device"        : "0",                         # NVIDIA RTX 3050 via CUDA

    # ── Detection & Tracking ───────────────────
    "conf"          : 0.35,                # Confidence threshold
    "iou"           : 0.5,                 # IoU threshold NMS
    "imgsz"         : 640,                 # Ukuran inferensi
    "tracker"       : "bytetrack.yaml",    # ByteTrack (built-in Ultralytics)
    # Opsi lain: "botsort.yaml" — lebih akurat tapi lebih lambat

    # ── Kelas yang ditampilkan ──────────────────
    # None = tampilkan semua kelas
    # Contoh filter hanya orang & kendaraan: [0, 2, 3, 5, 7]
    "filter_classes": [0, 2, 3, 5, 7],

    # ── ROI (Region of Interest) ────────────────
    "use_roi"       : False,
    "is_drawing_roi": False,
    "roi_normalized": [],

    # ── Trail (jejak gerak objek) ───────────────
    "trail_enabled" : True,                # Tampilkan jejak pergerakan objek
    "trail_length"  : 30,                  # Panjang trail dalam frame

    # ── Output ─────────────────────────────────
    "output_dir"    : os.path.join(os.path.dirname(os.path.abspath(__file__)), "CCTV_Output"),
    "save_video"    : False,               # Mulai rekam otomatis saat script jalan
    "video_fps"     : 15,                  # FPS output video
    "video_codec"   : "mp4v",             # Codec video output

    # ── Reconnect ──────────────────────────────
    "reconnect_delay"   : 3,              # Detik tunggu sebelum reconnect
    "max_reconnect"     : 20,             # Maksimal percobaan reconnect (0 = tak terbatas)
    "stream_timeout"    : 10,             # Timeout baca frame (detik)

    # ── Display ────────────────────────────────
    "window_name"   : "CCTV Sukoharjo — YOLOv8 Tracker",
    "window_width"  : 1280,               # Resize tampilan (0 = ukuran asli)
    "window_height" : 720,
    "show_fps"      : True,
    "show_count"    : True,               # Tampilkan jumlah objek per kelas
    "show_track_id" : True,
}

# ── Warna per kelas (COCO 80 kelas) ─────────────────────────
# Generate otomatis menggunakan HSV supaya mudah dibedakan
def generate_colors(n: int = 80) -> list:
    colors = []
    for i in range(n):
        hue = int(i * 180 / n)
        color_hsv = np.array([[[hue, 220, 220]]], dtype=np.uint8)
        color_bgr = cv2.cvtColor(color_hsv, cv2.COLOR_HSV2BGR)[0][0]
        colors.append(tuple(int(c) for c in color_bgr))
    return colors

CLASS_COLORS = generate_colors(80)

def load_roi():
    try:
        if os.path.exists("roi.json"):
            with open("roi.json", "r") as f:
                return json.load(f)
    except Exception as e:
        print(f"Failed to load ROI: {e}")
    return []

CFG["roi_normalized"] = load_roi()

# ══════════════════════════════════════════════
#  SETUP LOGGING
# ══════════════════════════════════════════════
def setup_logging() -> logging.Logger:
    fmt    = logging.Formatter("[%(asctime)s] %(levelname)-8s — %(message)s",
                                datefmt="%H:%M:%S")
    logger = logging.getLogger("CCTVTracker")
    logger.setLevel(logging.DEBUG)

    ch = logging.StreamHandler(sys.stdout)
    ch.setLevel(logging.INFO)
    ch.setFormatter(fmt)
    logger.addHandler(ch)

    # Juga log ke file
    out_dir = Path(CFG["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    log_file = out_dir / f"tracker_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
    fh = logging.FileHandler(log_file, encoding="utf-8")
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(fmt)
    logger.addHandler(fh)

    return logger


# ══════════════════════════════════════════════
#  KONEKSI STREAM
# ══════════════════════════════════════════════
def connect_stream(url: str, logger: logging.Logger) -> cv2.VideoCapture | None:
    """
    Buka koneksi ke MJPEG stream ZoneMinder.
    Mengembalikan VideoCapture jika berhasil, None jika gagal.
    """
    logger.info(f"Mencoba koneksi ke stream...")

    # Set OpenCV environment supaya timeout tidak menggantung lama
    os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = (
        f"timeout;{CFG['stream_timeout'] * 1000000}"  # microseconds
    )

    cap = cv2.VideoCapture(url, cv2.CAP_FFMPEG)

    # Konfigurasi buffer kecil supaya frame selalu fresh (real-time)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    if not cap.isOpened():
        logger.error("Gagal membuka stream.")
        return None

    # Baca satu frame test
    ret, frame = cap.read()
    if not ret or frame is None:
        logger.error("Stream terbuka tapi tidak bisa baca frame.")
        cap.release()
        return None

    h, w = frame.shape[:2]
    logger.info(f"Stream terhubung! Resolusi: {w}x{h}")
    return cap


# ══════════════════════════════════════════════
#  OVERLAY: FPS COUNTER
# ══════════════════════════════════════════════
class FPSCounter:
    """Rolling average FPS dari N frame terakhir."""
    def __init__(self, window: int = 30):
        self.times   = deque(maxlen=window)
        self.last_t  = time.time()

    def tick(self) -> float:
        now = time.time()
        self.times.append(now - self.last_t)
        self.last_t = now
        if len(self.times) == 0:
            return 0.0
        return 1.0 / (sum(self.times) / len(self.times))


# ══════════════════════════════════════════════
#  TRAIL MANAGER — Jejak pergerakan objek
# ══════════════════════════════════════════════
class TrailManager:
    """
    Menyimpan histori posisi center tiap track ID.
    Digunakan untuk menggambar garis jejak pergerakan.
    """
    def __init__(self, max_len: int = 30):
        # {track_id: deque of (cx, cy)}
        self.trails: dict[int, deque] = defaultdict(
            lambda: deque(maxlen=max_len)
        )

    def update(self, track_id: int, cx: int, cy: int):
        self.trails[track_id].append((cx, cy))

    def draw(self, frame: np.ndarray, track_id: int, color: tuple):
        """Gambar trail sebagai garis dengan opacity menurun ke belakang."""
        pts = list(self.trails.get(track_id, []))
        if len(pts) < 2:
            return
        for i in range(1, len(pts)):
            # Opacity makin terang untuk titik yang lebih baru
            alpha  = i / len(pts)
            thick  = max(1, int(2 * alpha))
            c      = tuple(int(ch * alpha) for ch in color)
            cv2.line(frame, pts[i - 1], pts[i], c, thick)

    def cleanup(self, active_ids: set):
        """Hapus trail untuk track ID yang sudah tidak aktif."""
        stale = [tid for tid in self.trails if tid not in active_ids]
        for tid in stale:
            del self.trails[tid]


# ══════════════════════════════════════════════
#  DRAW OVERLAY
# ══════════════════════════════════════════════
def draw_detections(
    frame      : np.ndarray,
    results,
    trails     : TrailManager,
    class_names: list[str],
    cfg        : dict,
) -> tuple[np.ndarray, dict]:
    """
    """
    class_counts = defaultdict(int)
    active_ids   = set()

    h, w = frame.shape[:2]
    roi_pts = None
    
    # Draw drawing points
    if cfg.get("is_drawing_roi") and cfg.get("roi_normalized"):
        for pt in cfg["roi_normalized"]:
            px, py = int(pt[0] * w), int(pt[1] * h)
            cv2.circle(frame, (px, py), 4, (0, 255, 0), -1)
            
        # Temp shape preview
        temp_pts = [[int(pt[0] * w), int(pt[1] * h)] for pt in cfg["roi_normalized"]]
        if cfg.get("current_mouse_pos"):
            mx, my = int(cfg["current_mouse_pos"][0] * w), int(cfg["current_mouse_pos"][1] * h)
            temp_pts.append([mx, my])
            
        if len(temp_pts) >= 2:
            pts_arr = np.array(temp_pts, np.int32)
            cv2.polylines(frame, [pts_arr], isClosed=True, color=(0, 255, 0), thickness=2)
            
    if cfg.get("use_roi") and not cfg.get("is_drawing_roi") and len(cfg.get("roi_normalized", [])) >= 3:
        roi_pts = np.array([[int(pt[0] * w), int(pt[1] * h)] for pt in cfg["roi_normalized"]], np.int32)
        roi_pts = roi_pts.reshape((-1, 1, 2))
        cv2.polylines(frame, [roi_pts], isClosed=True, color=(0, 0, 255), thickness=2)

    if results is None or len(results) == 0:
        return frame, class_counts

    result = results[0]

    # Cek apakah ada tracking result
    if result.boxes is None or len(result.boxes) == 0:
        return frame, class_counts

    boxes  = result.boxes
    has_id = boxes.id is not None  # Track ID tersedia setelah model.track()

    for i, box in enumerate(boxes):
        # ── Ambil koordinat & info ───────────────────────
        x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
        
        # ── Filter ROI ───────────────────────────────────
        if roi_pts is not None:
            cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
            if cv2.pointPolygonTest(roi_pts, (float(cx), float(cy)), False) >= 0:
                continue

        conf            = float(box.conf[0])
        cls_id          = int(box.cls[0])
        cls_name        = class_names[cls_id] if cls_id < len(class_names) else str(cls_id)
        track_id        = int(boxes.id[i]) if has_id else -1

        # ── Filter kelas ─────────────────────────────────
        if cfg["filter_classes"] and cls_id not in cfg["filter_classes"]:
            continue

        color = CLASS_COLORS[cls_id % len(CLASS_COLORS)]
        cx, cy = (x1 + x2) // 2, (y1 + y2) // 2

        # ── Update trail ─────────────────────────────────
        if cfg["trail_enabled"] and track_id >= 0:
            trails.update(track_id, cx, cy)
            trails.draw(frame, track_id, color)
            active_ids.add(track_id)

        # ── Bounding box ─────────────────────────────────
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

        # ── Label ─────────────────────────────────────────
        if cfg["show_track_id"] and track_id >= 0:
            label = f"#{track_id} {cls_name} {conf:.2f}"
        else:
            label = f"{cls_name} {conf:.2f}"

        # Background label supaya terbaca
        (lw, lh), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
        cv2.rectangle(frame, (x1, y1 - lh - baseline - 4), (x1 + lw + 4, y1), color, -1)
        cv2.putText(
            frame, label,
            (x1 + 2, y1 - baseline - 2),
            cv2.FONT_HERSHEY_SIMPLEX, 0.55,
            (255, 255, 255), 1, cv2.LINE_AA
        )

        class_counts[cls_name] += 1

    # Bersihkan trail yang tidak aktif
    trails.cleanup(active_ids)
    return frame, class_counts


def draw_hud(
    frame        : np.ndarray,
    fps          : float,
    class_counts : dict,
    is_recording : bool,
    is_paused    : bool,
    cfg          : dict,
) -> np.ndarray:
    """
    Gambar HUD (Heads-Up Display): FPS, jumlah objek, status rekam.
    """
    h, w = frame.shape[:2]

    # ── Panel kiri atas — FPS ────────────────────────────
    if cfg["show_fps"]:
        fps_text = f"FPS: {fps:.1f}"
        cv2.putText(frame, fps_text, (10, 28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2, cv2.LINE_AA)

    # ── Timestamp ────────────────────────────────────────
    ts = datetime.now().strftime("%Y-%m-%d  %H:%M:%S")
    cv2.putText(frame, ts, (10, h - 12),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 200), 1, cv2.LINE_AA)

    # ── Jumlah objek per kelas (kanan atas) ──────────────
    if cfg["show_count"] and class_counts:
        total  = sum(class_counts.values())
        y_off  = 28
        cv2.putText(frame, f"Total: {total}", (w - 160, y_off),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2, cv2.LINE_AA)
        for cls_name, count in sorted(class_counts.items(), key=lambda x: -x[1]):
            y_off += 22
            cv2.putText(frame, f"  {cls_name}: {count}", (w - 160, y_off),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1, cv2.LINE_AA)

    # ── Indikator REC (merah, kiri atas) ─────────────────
    if is_recording:
        cv2.circle(frame, (w - 25, 18), 9, (0, 0, 220), -1)
        cv2.putText(frame, "REC", (w - 60, 23),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 220), 2, cv2.LINE_AA)

    # ── Indikator PAUSE ───────────────────────────────────
    if is_paused:
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (w, h), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.35, frame, 0.65, 0, frame)
        cv2.putText(frame, "PAUSED", (w // 2 - 70, h // 2),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 200, 255), 3, cv2.LINE_AA)

    return frame


# ══════════════════════════════════════════════
#  VIDEO WRITER HELPER
# ══════════════════════════════════════════════
def make_video_writer(frame: np.ndarray, cfg: dict) -> cv2.VideoWriter:
    """Buat VideoWriter baru dengan timestamp di nama file."""
    out_dir = Path(cfg["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    fname   = out_dir / f"rec_{datetime.now().strftime('%Y%m%d_%H%M%S')}.mp4"
    h, w    = frame.shape[:2]
    fourcc  = cv2.VideoWriter_fourcc(*cfg["video_codec"])
    writer  = cv2.VideoWriter(str(fname), fourcc, cfg["video_fps"], (w, h))
    return writer, str(fname)


# ══════════════════════════════════════════════
#  MOUSE CALLBACK
# ══════════════════════════════════════════════
def mouse_callback(event, x, y, flags, param):
    cfg, state = param
    if cfg.get("is_drawing_roi", False):
        dw = state.get("display_w", 0)
        dh = state.get("display_h", 0)
        if dw > 0 and dh > 0:
            nx = x / dw
            ny = y / dh
            
            if event == cv2.EVENT_MOUSEMOVE:
                cfg["current_mouse_pos"] = (nx, ny)
                
            elif event == cv2.EVENT_LBUTTONDOWN:
                cfg["roi_normalized"].append((nx, ny))
                logger.info(f"Added ROI point: ({nx:.2f}, {ny:.2f})")
                
            elif event == cv2.EVENT_LBUTTONDBLCLK:
                # Finish drawing
                cfg["is_drawing_roi"] = False
                cfg["current_mouse_pos"] = None
                try:
                    with open("roi.json", "w") as f:
                        json.dump(cfg["roi_normalized"], f)
                    logger.info("ROI disimpan ke roi.json")
                except Exception as e:
                    logger.error(f"Gagal simpan ROI: {e}")
                logger.info("Selesai menggambar ROI.")
                
            elif event == cv2.EVENT_RBUTTONDOWN:
                cfg["roi_normalized"].clear()
                try:
                    with open("roi.json", "w") as f:
                        json.dump([], f)
                except:
                    pass
                logger.info("ROI cleared.")

# ══════════════════════════════════════════════
#  LOOP UTAMA
# ══════════════════════════════════════════════
def run(cfg: dict, logger: logging.Logger):
    """Loop utama: baca stream → inferensi → tampilkan."""

    # ── Load model ───────────────────────────────────────
    logger.info(f"Loading model: {cfg['model']}")
    model = YOLO(cfg["model"], task="detect")
    # Device ditentukan saat inferensi via parameter device= di model.track()
    # Tidak perlu model.to() karena Ultralytics handle ini secara internal
    class_names = model.names  # dict {id: nama}
    logger.info(f"Model loaded. Kelas: {list(class_names.values())[:10]}...")

    # ── Siapkan output folder ────────────────────────────
    Path(cfg["output_dir"]).mkdir(parents=True, exist_ok=True)

    # ── State ────────────────────────────────────────────
    fps_counter  = FPSCounter(window=30)
    trails       = TrailManager(max_len=cfg["trail_length"])
    is_recording = cfg["save_video"]
    is_paused    = False
    video_writer = None
    reconnect_count = 0

    # Buat window SEBELUM loop — wajib di Windows agar WND_PROP terbaca benar
    cv2.namedWindow(cfg["window_name"], cv2.WINDOW_NORMAL)
    if cfg["window_width"] > 0:
        cv2.resizeWindow(cfg["window_name"], cfg["window_width"], cfg["window_height"])

    state = {"display_w": cfg["window_width"], "display_h": cfg["window_height"]}
    cv2.setMouseCallback(cfg["window_name"], mouse_callback, param=(cfg, state))

    cap = None

    try:
        while True:
            # ── Koneksi / Reconnect ──────────────────────
            if cap is None or not cap.isOpened():
                if cfg["max_reconnect"] > 0 and reconnect_count >= cfg["max_reconnect"]:
                    logger.error(f"Gagal reconnect setelah {reconnect_count} percobaan. Berhenti.")
                    break

                logger.info(f"Reconnect #{reconnect_count + 1}...")
                cap = connect_stream(cfg["stream_url"], logger)

                if cap is None:
                    reconnect_count += 1
                    logger.warning(f"Reconnect gagal. Tunggu {cfg['reconnect_delay']}s...")
                    time.sleep(cfg["reconnect_delay"])
                    continue
                else:
                    reconnect_count = 0
                    logger.info("Koneksi berhasil.")

            # ── Baca Frame ───────────────────────────────
            ret, frame = cap.read()

            if not ret or frame is None:
                logger.warning("Frame drop / stream putus. Mencoba reconnect...")
                cap.release()
                cap = None
                time.sleep(cfg["reconnect_delay"])
                continue

            # ── Pause ────────────────────────────────────
            if is_paused:
                display = frame.copy()
                display = draw_hud(display, 0, {}, is_recording, True, cfg)
                if cfg["window_width"] > 0:
                    display = cv2.resize(display, (cfg["window_width"], cfg["window_height"]))
                cv2.imshow(cfg["window_name"], display)
                key = cv2.waitKey(30) & 0xFF
                if key == ord("p"):
                    is_paused = False
                elif key == ord("q"):
                    break
                continue

            # ── Inferensi + Tracking ──────────────────────
            # model.track() = detect + assign track ID (ByteTrack)
            results = model.track(
                source   = frame,
                conf     = cfg["conf"],
                iou      = cfg["iou"],
                imgsz    = cfg["imgsz"],
                tracker  = cfg["tracker"],
                device   = cfg["device"],
                classes  = cfg["filter_classes"],
                persist  = True,     # Wajib True agar track ID konsisten antar frame
                verbose  = False,    # Matikan print ultralytics per frame
            )

            # ── Update FPS ───────────────────────────────
            fps = fps_counter.tick()

            # ── Gambar Deteksi ───────────────────────────
            annotated, class_counts = draw_detections(
                frame, results, trails, class_names, cfg
            )

            # ── Gambar HUD ───────────────────────────────
            annotated = draw_hud(
                annotated, fps, class_counts, is_recording, is_paused, cfg
            )

            # ── Rekam Video ──────────────────────────────
            if is_recording:
                if video_writer is None:
                    video_writer, vpath = make_video_writer(annotated, cfg)
                    logger.info(f"Mulai rekam: {vpath}")
                video_writer.write(annotated)

            # ── Resize untuk tampilan ────────────────────
            display = annotated
            if cfg["window_width"] > 0:
                display = cv2.resize(
                    annotated, (cfg["window_width"], cfg["window_height"])
                )
                state["display_w"] = cfg["window_width"]
                state["display_h"] = cfg["window_height"]
            else:
                h, w = frame.shape[:2]
                state["display_w"] = w
                state["display_h"] = h

            cv2.imshow(cfg["window_name"], display)

            # ── Keyboard Controls ────────────────────────
            key = cv2.waitKey(1) & 0xFF

            if key == ord("q"):
                # Quit
                logger.info("Keluar.")
                break

            elif key == ord("s"):
                # Screenshot
                ts    = datetime.now().strftime("%Y%m%d_%H%M%S")
                fname = Path(cfg["output_dir"]) / f"screenshot_{ts}.jpg"
                cv2.imwrite(str(fname), annotated)
                logger.info(f"Screenshot: {fname}")

            elif key == ord("r"):
                # Toggle rekaman
                is_recording = not is_recording
                if is_recording:
                    video_writer, vpath = make_video_writer(annotated, cfg)
                    logger.info(f"Mulai rekam: {vpath}")
                else:
                    if video_writer:
                        video_writer.release()
                        video_writer = None
                    logger.info("Rekaman dihentikan.")

            elif key == ord("p"):
                # Pause
                is_paused = True
                logger.info("Paused.")

            elif key == ord("f"):
                # Toggle filter — tampilkan semua atau hanya filter
                if cfg["filter_classes"] is None:
                    cfg["filter_classes"] = [0, 2, 3, 5, 7]
                    logger.info("Filter aktif: person, car, motorcycle, bus, truck")
                else:
                    cfg["filter_classes"] = None
                    logger.info("Filter dinonaktifkan — tampilkan semua kelas.")

            elif key == ord("i"):
                # Toggle mode gambar ROI
                cfg["is_drawing_roi"] = not cfg.get("is_drawing_roi", False)
                if cfg["is_drawing_roi"]:
                    cfg["use_roi"] = True
                    cfg["roi_normalized"] = [] # Reset on new draw
                    cfg["current_mouse_pos"] = None
                    logger.info("Mode gambar ROI aktif. Klik kiri: tambah titik. Double click: selesai. Klik kanan: reset.")
                else:
                    cfg["current_mouse_pos"] = None
                    logger.info("Mode gambar ROI dibatalkan/dinonaktifkan.")

            elif key == ord("o"):
                # Toggle filter ROI
                cfg["use_roi"] = not cfg.get("use_roi", False)
                logger.info(f"Filter ROI {'aktif' if cfg['use_roi'] else 'nonaktif'}.")

            # Cek jika window di-close lewat tombol X
            # WND_PROP_AUTOSIZE lebih reliable dari WND_PROP_VISIBLE di Windows
            try:
                if cv2.getWindowProperty(cfg["window_name"], cv2.WND_PROP_AUTOSIZE) < 0:
                    logger.info("Window ditutup.")
                    break
            except cv2.error:
                logger.info("Window ditutup.")
                break

    finally:
        # ── Cleanup ──────────────────────────────────────
        logger.info("Membersihkan resources...")
        if cap is not None:
            cap.release()
        if video_writer is not None:
            video_writer.release()
            logger.info("Video rekaman disimpan.")
        cv2.destroyAllWindows()
        logger.info("Selesai.")


# ══════════════════════════════════════════════
#  ENTRY POINT
# ══════════════════════════════════════════════
if __name__ == "__main__":
    logger = setup_logging()

    logger.info("╔══════════════════════════════════════════════════╗")
    logger.info("║     CCTV Real-Time Tracker — YOLOv8m + ByteTrack ║")
    logger.info("╚══════════════════════════════════════════════════╝")
    logger.info(f"Stream : {CFG['stream_url'][:60]}...")
    logger.info(f"Model  : {CFG['model']} | Tracker: {CFG['tracker']}")
    logger.info("")
    logger.info("Keyboard Controls:")
    logger.info("  Q — Quit          S — Screenshot")
    logger.info("  R — Toggle rekam  P — Pause/Resume")
    logger.info("  F — Toggle filter kelas")
    logger.info("  I — Toggle draw ROI mode (Left Click: Add point, Right Click: Clear)")
    logger.info("  O — Toggle use ROI")
    logger.info("")

    try:
        run(CFG, logger)
    except KeyboardInterrupt:
        logger.info("Dihentikan manual (Ctrl+C).")
    except Exception as e:
        logger.exception(f"Error tidak terduga: {e}")