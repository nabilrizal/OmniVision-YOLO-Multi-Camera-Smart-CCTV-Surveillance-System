import cv2
import time
import os
import threading
import queue
import logging
import warnings
import base64
import json
import uuid
from datetime import datetime
from collections import defaultdict
import numpy as np
import math

from ultralytics import YOLO
from flask import Flask, render_template, request, jsonify, Response
from flask_cors import CORS

try:
    import torch
    _CUDA_AVAILABLE = torch.cuda.is_available()
except Exception:
    torch = None
    _CUDA_AVAILABLE = False

from dsp_filters import build_online_filter
from dsp_logging import SpeedLogger, TrafficLogger

try:
    from deep_sort_realtime.deepsort_tracker import DeepSort
    DEEPSORT_AVAILABLE = True
except ImportError:
    DEEPSORT_AVAILABLE = False

# Configure logging
warnings.filterwarnings("ignore", message=".*'half' is deprecated.*")
logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(levelname)-8s â€” [%(threadName)s] %(message)s", datefmt="%H:%M:%S")
logger = logging.getLogger(__name__)

app = Flask(__name__)
CORS(app)

# ===== CONFIGURATION SECTION =====
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.environ.get("MODEL_DIR", os.path.join(BASE_DIR, "models"))
os.makedirs(MODEL_DIR, exist_ok=True)
TRAIN_ASSET_DIR = os.path.join(BASE_DIR, "train-asset")
os.makedirs(TRAIN_ASSET_DIR, exist_ok=True)

MODEL_NAME = "yolov8n.pt" if _CUDA_AVAILABLE else "yolov8n_openvino_model"
DEVICE = "0" if _CUDA_AVAILABLE else "cpu"
TRACKER = "bytetrack.yaml"

def resolve_model_path(model_name):
    if not model_name:
        return model_name
    if os.path.isabs(model_name) and os.path.exists(model_name):
        return model_name
    candidate = os.path.join(MODEL_DIR, model_name)
    if os.path.exists(candidate):
        return candidate
    return model_name

def _model_stem(name):
    name = str(name).strip()
    if name.endswith("_openvino_model"):
        return name[: -len("_openvino_model")]
    if name.endswith(".pt"):
        return name[:-3]
    return name

def _preferred_model_for_stem(entries):
    openvino = [e for e in entries if e.endswith("_openvino_model")]
    pts = [e for e in entries if e.endswith(".pt")]
    if _CUDA_AVAILABLE and pts:
        return pts[0]
    if openvino:
        return openvino[0]
    if pts:
        return pts[0]
    return entries[0] if entries else None

def inference_device(model_name):
    resolved = resolve_model_path(model_name)
    if os.path.isdir(resolved) and any(f.endswith(".xml") for f in os.listdir(resolved)):
        return "intel:gpu"
    if _CUDA_AVAILABLE:
        return "0"
    return "cpu"

def infer_task(model_name):
    name = str(model_name).lower()
    if "pose" in name:
        return "pose"
    if "-seg" in name or "segment" in name:
        return "segment"
    if "-cls" in name or "classify" in name:
        return "classify"
    if "obb" in name:
        return "obb"
    return "detect"

def find_model_for_task(task):
    if _CUDA_AVAILABLE:
        preferred = {
            'detect': ['yolov8n.pt', 'yolov8n_openvino_model'],
            'pose': ['yolov8n-pose.pt', 'yolov8n-pose_openvino_model'],
            'segment': ['yolov8n-seg.pt', 'yolov8n-seg_openvino_model'],
            'classify': ['yolov8n-cls.pt', 'yolov8n-cls_openvino_model'],
            'obb': ['yolov8n-obb.pt', 'yolov8n-obb_openvino_model'],
        }
    else:
        preferred = {
            'detect': ['yolov8n_openvino_model', 'yolov8n.pt'],
            'pose': ['yolov8n-pose_openvino_model', 'yolov8n-pose.pt'],
            'segment': ['yolov8n-seg_openvino_model', 'yolov8n-seg.pt'],
            'classify': ['yolov8n-cls_openvino_model', 'yolov8n-cls.pt'],
            'obb': ['yolov8n-obb_openvino_model', 'yolov8n-obb.pt'],
        }
    for name in preferred.get(task, []):
        if os.path.exists(os.path.join(MODEL_DIR, name)):
            return name
    # Fall back to the downloadable .pt name so Ultralytics can fetch it automatically.
    choices = preferred.get(task, [])
    if choices:
        return choices[-1]
    markers = {
        'detect': [],
        'pose': ['-pose'],
        'segment': ['-seg'],
        'classify': ['-cls'],
    }
    try:
        for entry in os.listdir(MODEL_DIR):
            if any(marker in entry.lower() for marker in markers.get(task, [])):
                return entry
    except OSError:
        pass
    return 'yolov8n.pt'

MODEL_NAME = find_model_for_task('detect')
model_lock = threading.Lock()
models_pool = {}

GLOBAL_CONFIG = {
    'filter_classes': [0, 2, 3, 5, 7],
    'auto_enhance': False
}

def get_or_load_model(model_name):
    resolved = resolve_model_path(model_name)
    if resolved not in models_pool:
        logger.info(f"Loading YOLO model: {resolved}")
        model = YOLO(resolved, task=infer_task(model_name))
        try:
            model.to(DEVICE)
        except:
            pass
        models_pool[resolved] = model
    return models_pool[resolved]

# Generate class colors
def generate_colors(n=80):
    colors = []
    for i in range(n):
        hue = int(i * 180 / n)
        color_hsv = np.array([[[hue, 220, 220]]], dtype=np.uint8)
        color_bgr = cv2.cvtColor(color_hsv, cv2.COLOR_HSV2BGR)[0][0]
        colors.append(tuple(int(c) for c in color_bgr))
    return colors
CLASS_COLORS = generate_colors()

# Multi-Stream State Management
streams = {}

class StreamContext:
    def __init__(self, stream_id, config):
        self.stream_id = stream_id
        self.config = {
            'name': config.get('name', f'Camera {stream_id}'),
            'source_type': config.get('source_type', 'url'),
            'cctv_url': config.get('cctv_url', ''),
            'is_streaming': False,
            'use_scraper': config.get('use_scraper', False),
            'auto_screenshot': config.get('auto_screenshot', False),
            'tracker_type': config.get('tracker_type', 'bytetrack'),
            'model_name': config.get('model_name', MODEL_NAME),
            'task_mode': config.get('task_mode', 'detect'),
            'conf_threshold': config.get('conf_threshold', 0.35),
            'iou_threshold': config.get('iou_threshold', 0.5),
            'imgsz': 640,
            'filter_classes': list(GLOBAL_CONFIG['filter_classes']),
            'frame_width': 0,
            'frame_height': 0,
            'use_roi': config.get('use_roi', False),
            'roi_normalized': config.get('roi_normalized', []),
            'detect_speed_bale_padi': config.get('detect_speed_bale_padi', False),
            'detect_traffic_jam': config.get('detect_traffic_jam', False),
            'speed_filter': config.get('speed_filter', 'ema'),
            'speed_filter_tau': float(config.get('speed_filter_tau', 0.5)),
            'speed_filter_window_s': float(config.get('speed_filter_window_s', 2.0)),
            'speed_filter_cutoff': float(config.get('speed_filter_cutoff', 1.0)),
            'speed_filter_fs': float(config.get('speed_filter_fs', 20.0)),
            'speed_filter_order': int(config.get('speed_filter_order', 2)),
            'speed_filter_hampel_window': int(config.get('speed_filter_hampel_window', 7)),
            'speed_filter_hampel_sigma': float(config.get('speed_filter_hampel_sigma', 3.0)),
            'speed_max_dt': float(config.get('speed_max_dt', 2.0)),
            'm_per_px': config.get('m_per_px'),
            'm_per_px_x': config.get('m_per_px_x'),
            'm_per_px_y': config.get('m_per_px_y'),
            'enable_speed_log': bool(config.get('enable_speed_log', True)),
            'enable_traffic_log': bool(config.get('enable_traffic_log', True)),
            'log_dir': config.get('log_dir', os.path.join(BASE_DIR, 'logs')),
            'traffic_debounce_s': float(config.get('traffic_debounce_s', 2.0)),
            'traffic_slow_kmh': float(config.get('traffic_slow_kmh', 20.0)),
            'traffic_slow_px_s': float(config.get('traffic_slow_px_s', 20.0))
        }
        self.stop_event = threading.Event()
        self.frame_queue = queue.Queue(maxsize=3)
        self.broadcast_queue = queue.Queue(maxsize=10)
        self.interaction_queue = queue.Queue()
        
        self.deepsort_tracker = None
        if self.config['tracker_type'] == 'deepsort' and DEEPSORT_AVAILABLE:
            self.deepsort_tracker = DeepSort(max_age=30, n_init=3)
            
        self.detection_count = defaultdict(int)
        self.tracked_ids = set()
        self.track_start_times = {}
        self.track_start_positions = {}
        self.current_hour = datetime.now().hour
        self.current_vehicle_count = 0
        self.avg_speed_px_s = 0.0
        self.avg_speed_kmh = 0.0
        self.speed_unit = 'px'
        self.speed_tracks = {}
        self.speed_logger = None
        self.traffic_logger = None
        self.traffic_status = 'Tidak Aktif'
        self.traffic_raw_status = 'Tidak Aktif'
        self.traffic_candidate = None
        self.traffic_candidate_since = 0.0

        self.capture_thread = None
        self.inference_thread = None

    def start_logging(self):
        if self.config.get('enable_speed_log', True) and self.speed_logger is None:
            self.speed_logger = SpeedLogger(self.stream_id, self.config['log_dir'])
        if self.config.get('enable_traffic_log', True) and self.traffic_logger is None:
            self.traffic_logger = TrafficLogger(self.stream_id, self.config['log_dir'])

    def close_logging(self):
        if self.speed_logger is not None:
            self.speed_logger.close()
            self.speed_logger = None
        if self.traffic_logger is not None:
            self.traffic_logger.close()
            self.traffic_logger = None

    def log_speed_rows(self, rows):
        if self.speed_logger is not None and rows:
            self.speed_logger.log_many(rows)

    def log_traffic_row(self, row):
        if self.traffic_logger is not None:
            self.traffic_logger.log(row)

def load_all_roi():
    try:
        roi_path = os.path.join(BASE_DIR, "roi_multi.json")
        if os.path.exists(roi_path):
            with open(roi_path, "r") as f:
                return json.load(f)
    except Exception as e:
        logger.error(f"Failed to load ROIs: {e}")
    return {}

def save_all_roi():
    try:
        roi_path = os.path.join(BASE_DIR, "roi_multi.json")
        data = {s_id: ctx.config['roi_normalized'] for s_id, ctx in streams.items()}
        with open(roi_path, "w") as f:
            json.dump(data, f)
    except Exception as e:
        logger.error(f"Failed to save ROIs: {e}")

# Load default stream if none exists
def init_default_stream():
    if not streams:
        default_id = "default"
        rois = load_all_roi()
        default_roi = rois.get(default_id, [])
        streams[default_id] = StreamContext(default_id, {
            'name': 'Simpang Bale Padi',
            'cctv_url': "https://zmcctv.sukoharjokab.go.id/zm/cgi-bin/nph-zms?mode=jpeg&monitor=80&scale=100&maxfps=30&buffer=100&user=user&pass=user",
            'model_name': 'yolov8m.pt',
            'roi_normalized': default_roi
        })

init_default_stream()

def save_train_asset(frame, cls_name, track_id):
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    filename = f"vehicle_{cls_name}_{track_id}_{timestamp}.jpg"
    filepath = os.path.join(TRAIN_ASSET_DIR, filename)
    cv2.imwrite(filepath, frame)
    logger.info(f"Auto-screenshot saved: {filename}")

def connect_stream(url, source_type='url'):
    if source_type == 'url':
        os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "timeout;10000000"
        cap = cv2.VideoCapture(url, cv2.CAP_FFMPEG)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    elif source_type == 'device':
        try:
            device_id = int(url)
            cap = cv2.VideoCapture(device_id)
        except ValueError:
            cap = cv2.VideoCapture(url)
    else:
        # file
        cap = cv2.VideoCapture(url)
        
    if not cap.isOpened():
        return None
    ret, frame = cap.read()
    if not ret or frame is None:
        cap.release()
        return None
    return cap

def frame_capture_worker(ctx: StreamContext):
    if ctx.config['use_scraper']:
        logger.info(f"[{ctx.stream_id}] Starting capture worker (Playwright)...")
        from playwright.sync_api import sync_playwright
        try:
            with sync_playwright() as p:
                browser = p.chromium.launch(headless=True)
                page = browser.new_page(viewport={'width': 1280, 'height': 720})
                page.goto(ctx.config['cctv_url'])
                page.wait_for_timeout(2000)
                
                ctx.config['frame_width'] = 1280
                ctx.config['frame_height'] = 720
                
                while not ctx.stop_event.is_set():
                    while not ctx.interaction_queue.empty():
                        try:
                            action = ctx.interaction_queue.get_nowait()
                            if action['type'] == 'click':
                                page.mouse.click(action['x'], action['y'])
                            elif action['type'] == 'scroll':
                                page.mouse.wheel(0, action['deltaY'])
                        except queue.Empty:
                            break
                        except Exception as e:
                            logger.error(f"[{ctx.stream_id}] Playwright interaction error: {e}")

                    try:
                        screenshot_bytes = page.screenshot(type='jpeg', quality=80)
                        frame = cv2.imdecode(np.frombuffer(screenshot_bytes, np.uint8), cv2.IMREAD_COLOR)
                        if frame is not None:
                            try:
                                ctx.frame_queue.put((frame, time.time()), block=False)
                            except queue.Full:
                                pass
                    except Exception as e:
                        logger.error(f"[{ctx.stream_id}] Playwright capture error: {e}")
                        time.sleep(1)
                
                browser.close()
        except Exception as e:
            logger.error(f"[{ctx.stream_id}] Failed to start Playwright: {e}")
            return
    else:
        logger.info(f"[{ctx.stream_id}] Starting capture worker (OpenCV)...")
        cap = None
        reconnect_delay = 3
        
        while not ctx.stop_event.is_set():
            if cap is None or not cap.isOpened():
                cap = connect_stream(ctx.config['cctv_url'], ctx.config.get('source_type', 'url'))
                if cap is None:
                    time.sleep(reconnect_delay)
                    continue
                
                ret, frame = cap.read()
                if ret and frame is not None:
                    ctx.config['frame_height'], ctx.config['frame_width'] = frame.shape[:2]
            
            ret, frame = cap.read()
            if not ret or frame is None:
                if cap: cap.release()
                cap = None
                time.sleep(reconnect_delay)
                continue
                
            try:
                ctx.frame_queue.put((frame, time.time()), block=False)
                if ctx.config.get('source_type') == 'file':
                    time.sleep(0.03)
            except queue.Full:
                if ctx.config.get('source_type') == 'file':
                    time.sleep(0.03)
                pass
                
        if cap: cap.release()
    logger.info(f"[{ctx.stream_id}] Capture worker stopped.")

def _positive_float(value):
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    return value if value > 0 else None


def speed_calibration(ctx, frame_w, frame_h):
    mx = _positive_float(ctx.config.get('m_per_px_x'))
    my = _positive_float(ctx.config.get('m_per_px_y'))
    if mx is not None and my is not None:
        return mx, my, 'config_xy'
    m = _positive_float(ctx.config.get('m_per_px'))
    if m is not None:
        return m, m, 'config'
    # Default to the previously hardcoded Bale Padi calibration until field calibration is available.
    return 20.35 / max(frame_w, 1), 43.93 / max(frame_h, 1), 'bale_padi_default'


def cleanup_speed_tracks(ctx, now, max_age_s=5.0):
    stale = [key for key, state in ctx.speed_tracks.items() if now - state['t'] > max_age_s]
    for key in stale:
        ctx.speed_tracks.pop(key, None)


def update_track_speed(ctx, track_key, cls_name, cx, cy, t_capture, frame_w, frame_h):
    state = ctx.speed_tracks.get(track_key)
    if state is None:
        ctx.speed_tracks[track_key] = {
            't': float(t_capture),
            'cx': float(cx),
            'cy': float(cy),
            'filter': build_online_filter(
                ctx.config.get('speed_filter', 'ema'),
                ctx.config.get('speed_filter_tau', 0.5),
                ctx.config.get('speed_filter_window_s', 2.0),
                fs=ctx.config.get('speed_filter_fs', 20.0),
                cutoff_hz=ctx.config.get('speed_filter_cutoff', 1.0),
                order=ctx.config.get('speed_filter_order', 2),
                hampel_window=ctx.config.get('speed_filter_hampel_window', 7),
                hampel_sigma=ctx.config.get('speed_filter_hampel_sigma', 3.0),
            )
        }
        return None

    dt = float(t_capture) - state['t']
    max_dt = max(float(ctx.config.get('speed_max_dt', 2.0)), 1e-3)
    if dt <= 1e-3 or dt > max_dt:
        state['t'] = float(t_capture)
        state['cx'] = float(cx)
        state['cy'] = float(cy)
        if state['filter'] is not None:
            state['filter'].reset()
        return None

    dx_px = float(cx) - state['cx']
    dy_px = float(cy) - state['cy']
    d_px = math.hypot(dx_px, dy_px)
    v_raw_px_s = d_px / dt

    m_per_px_x, m_per_px_y, calibration = speed_calibration(ctx, frame_w, frame_h)
    if m_per_px_x is not None:
        d_m = math.hypot(dx_px * m_per_px_x, dy_px * m_per_px_y)
        v_raw_kmh = (d_m / dt) * 3.6
        unit = 'kmh'
        primary = v_raw_kmh
    else:
        v_raw_kmh = None
        unit = 'px'
        primary = v_raw_px_s

    filt = state['filter']
    v_filt = filt.update(primary, t_capture) if filt is not None else primary

    state['t'] = float(t_capture)
    state['cx'] = float(cx)
    state['cy'] = float(cy)

    row = (
        round(float(t_capture), 6), ctx.stream_id, track_key[1], cls_name,
        round(float(cx), 2), round(float(cy), 2), round(dt, 6), round(d_px, 4),
        round(v_raw_px_s, 4), round(v_filt, 4) if unit == 'px' else '',
        round(v_raw_kmh, 4) if v_raw_kmh is not None else '',
        round(v_filt, 4) if unit == 'kmh' else '', calibration
    )
    return {
        'row': row,
        'v_filt': v_filt,
        'v_raw': primary,
        'v_raw_kmh': v_raw_kmh,
        'v_raw_px_s': v_raw_px_s,
        'unit': unit
    }


def raw_traffic_status(ctx):
    count = ctx.current_vehicle_count
    if ctx.speed_unit == 'kmh':
        speed = ctx.avg_speed_kmh
        slow_limit = ctx.config.get('traffic_slow_kmh', 20.0)
    else:
        speed = ctx.avg_speed_px_s
        slow_limit = ctx.config.get('traffic_slow_px_s', 20.0)
    is_slow = count > 0 and speed < slow_limit

    if count < 10:
        return "Lancar"
    if count < 20:
        return "Padat" if is_slow else "Padat Lancar"
    if count < 30:
        return "Macet" if is_slow else "Padat"
    if count < 40:
        return "Macet Total" if is_slow else "Macet"
    return "Macet Total"


def update_traffic_status(ctx, now):
    if not ctx.config.get('detect_traffic_jam', False):
        ctx.traffic_status = 'Tidak Aktif'
        ctx.traffic_raw_status = 'Tidak Aktif'
        ctx.traffic_candidate = None
        return

    raw_status = raw_traffic_status(ctx)
    ctx.traffic_raw_status = raw_status
    debounce_s = max(float(ctx.config.get('traffic_debounce_s', 2.0)), 0.0)

    if ctx.traffic_candidate is None:
        ctx.traffic_candidate = raw_status
        ctx.traffic_candidate_since = now
        ctx.traffic_status = raw_status
    elif raw_status != ctx.traffic_candidate:
        ctx.traffic_candidate = raw_status
        ctx.traffic_candidate_since = now
    elif now - ctx.traffic_candidate_since >= debounce_s:
        ctx.traffic_status = raw_status

    age = now - ctx.traffic_candidate_since if ctx.traffic_candidate is not None else 0.0
    ctx.log_traffic_row((
        round(float(now), 6), ctx.stream_id, ctx.traffic_status, ctx.traffic_raw_status,
        ctx.current_vehicle_count, round(ctx.avg_speed_kmh, 4), round(ctx.avg_speed_px_s, 4),
        ctx.speed_unit, ctx.traffic_candidate, round(age, 4)
    ))


def render_detections(ctx: StreamContext, frame, results, tracks=None, t_capture=None):
    current_model = get_or_load_model(ctx.config['model_name'])
    class_names = current_model.names
    current_vehicle_count = 0
    speed_rows = []
    filtered_speeds = []
    raw_px_speeds = []
    speed_units = []
    if t_capture is None:
        t_capture = time.time()
    cleanup_speed_tracks(ctx, t_capture)
    
    if results is not None and len(results) > 0:
        res = results[0]
        if hasattr(res, 'probs') and res.probs is not None:
            annotated_frame = frame.copy()
            top1_idx = int(res.probs.top1)
            conf = float(res.probs.top1conf)
            cls_name = class_names[top1_idx] if top1_idx in class_names else str(top1_idx)
            
            cv2.putText(annotated_frame, f"Classify: {cls_name} ({conf:.2f})", (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
            
            track_key = (cls_name, -1)
            if track_key not in ctx.tracked_ids:
                ctx.tracked_ids.add(track_key)
                ctx.detection_count[cls_name] += 1
                if ctx.config['auto_screenshot']:
                    save_train_asset(frame, cls_name, -1)
                    
            cv2.putText(annotated_frame, f"Model: {ctx.config['model_name']}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            cv2.putText(annotated_frame, f"Device: {inference_device(ctx.config['model_name'])}", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            return annotated_frame, []
            
        elif (hasattr(res, 'masks') and res.masks is not None) or \
             (hasattr(res, 'keypoints') and res.keypoints is not None):
            annotated_frame = res.plot(labels=False, boxes=False)
        else:
            annotated_frame = frame.copy()
    else:
        annotated_frame = frame.copy()
    
    h, w = frame.shape[:2]
    roi_polygons = []
    if ctx.config['use_roi'] and ctx.config['roi_normalized']:
        for poly in ctx.config['roi_normalized']:
            if len(poly) >= 3:
                pts = np.array([[int(pt[0] * w), int(pt[1] * h)] for pt in poly], np.int32)
                pts = pts.reshape((-1, 1, 2))
                roi_polygons.append(pts)
                cv2.polylines(annotated_frame, [pts], isClosed=True, color=(0, 0, 255), thickness=2)
    
    if tracks is not None:
        for track in tracks:
            if not track.is_confirmed():
                continue
            
            track_id = int(track.track_id)
            ltrb = track.to_ltrb()
            x1, y1, x2, y2 = map(int, ltrb)
            cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
            
            if roi_polygons:
                in_roi = False
                for roi_pts in roi_polygons:
                    if cv2.pointPolygonTest(roi_pts, (float(cx), float(cy)), False) >= 0:
                        in_roi = True
                        break
                if in_roi:
                    continue
            
            cls_id = int(track.det_class) if track.det_class is not None else 0
            conf = float(track.det_conf) if track.det_conf is not None else 0.0
            
            cls_name = class_names[cls_id] if cls_id in class_names else str(cls_id)
            track_key = (cls_name, track_id)
            
            speed_info = None
            if cls_id in [2, 3, 5, 7]:
                current_vehicle_count += 1
                speed_info = update_track_speed(ctx, track_key, cls_name, cx, cy, t_capture, w, h)
                if speed_info is not None:
                    speed_rows.append(speed_info['row'])
                    filtered_speeds.append(speed_info['v_filt'])
                    raw_px_speeds.append(speed_info['v_raw_px_s'])
                    speed_units.append(speed_info['unit'])
            
            if track_key not in ctx.tracked_ids:
                ctx.tracked_ids.add(track_key)
                ctx.track_start_times[track_key] = t_capture
                ctx.track_start_positions[track_key] = (cx, cy)
                ctx.detection_count[cls_name] += 1
                if ctx.config['auto_screenshot']:
                    save_train_asset(frame, cls_name, track_id)
                
            color = CLASS_COLORS[cls_id % len(CLASS_COLORS)]
            cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), color, 2)
            
            label = f"#{track_id} {cls_name} {conf:.2f}"
            if ctx.config.get('detect_speed_bale_padi') and speed_info is not None:
                if speed_info['unit'] == 'kmh':
                    label += f" {speed_info['v_filt']:.1f}km/h"
                else:
                    label += f" {speed_info['v_filt']:.1f}px/s"
            
            (lw, lh), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
            cv2.rectangle(annotated_frame, (x1, y1 - lh - baseline - 4), (x1 + lw + 4, y1), color, -1)
            cv2.putText(annotated_frame, label, (x1 + 2, y1 - baseline - 2), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    else:
        if results is None or len(results) == 0 or results[0].boxes is None:
            pass
        else:
            boxes = results[0].boxes
            has_id = boxes.id is not None
            
            for i, box in enumerate(boxes):
                x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                
                if roi_polygons:
                    cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
                    in_roi = False
                    for roi_pts in roi_polygons:
                        if cv2.pointPolygonTest(roi_pts, (float(cx), float(cy)), False) >= 0:
                            in_roi = True
                            break
                    if in_roi:
                        continue

                cls_id = int(box.cls[0])
                conf = float(box.conf[0])
                
                if ctx.config['filter_classes'] and cls_id not in ctx.config['filter_classes']:
                    continue
                    
                cls_name = class_names[cls_id] if cls_id in class_names else str(cls_id)
                track_id = int(boxes.id[i]) if has_id else -1
                
                track_key = (cls_name, track_id)
                cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
                
                speed_info = None
                if cls_id in [2, 3, 5, 7]:
                    current_vehicle_count += 1
                    if track_id >= 0:
                        speed_info = update_track_speed(ctx, track_key, cls_name, cx, cy, t_capture, w, h)
                        if speed_info is not None:
                            speed_rows.append(speed_info['row'])
                            filtered_speeds.append(speed_info['v_filt'])
                            raw_px_speeds.append(speed_info['v_raw_px_s'])
                            speed_units.append(speed_info['unit'])
                if track_key not in ctx.tracked_ids:
                    ctx.tracked_ids.add(track_key)
                    ctx.track_start_times[track_key] = t_capture
                    ctx.track_start_positions[track_key] = (cx, cy)
                    if track_id >= 0:
                        ctx.detection_count[cls_name] += 1
                    elif track_id == -1 and 'tracker_off' not in ctx.tracked_ids:
                        ctx.detection_count[cls_name] += 1
                    
                    if ctx.config['auto_screenshot']:
                        save_train_asset(frame, cls_name, track_id)
                    
                color = CLASS_COLORS[cls_id % len(CLASS_COLORS)]
                
                cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), color, 2)
                
                if track_id >= 0:
                    label = f"#{track_id} {cls_name} {conf:.2f}"
                    if ctx.config.get('detect_speed_bale_padi') and speed_info is not None:
                        if speed_info['unit'] == 'kmh':
                            label += f" {speed_info['v_filt']:.1f}km/h"
                        else:
                            label += f" {speed_info['v_filt']:.1f}px/s"
                else:
                    label = f"{cls_name} {conf:.2f}"
                    
                (lw, lh), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
                cv2.rectangle(annotated_frame, (x1, y1 - lh - baseline - 4), (x1 + lw + 4, y1), color, -1)
                cv2.putText(annotated_frame, label, (x1 + 2, y1 - baseline - 2), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    
    cv2.putText(annotated_frame, f"Model: {ctx.config['model_name']}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    cv2.putText(annotated_frame, f"Device: {inference_device(ctx.config['model_name'])}", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                    
    ctx.current_vehicle_count = current_vehicle_count
    if speed_units:
        ctx.speed_unit = max(set(speed_units), key=speed_units.count)
    else:
        ctx.speed_unit = 'px'
    if filtered_speeds:
        if ctx.speed_unit == 'kmh':
            ctx.avg_speed_kmh = sum(filtered_speeds) / len(filtered_speeds)
        else:
            ctx.avg_speed_px_s = sum(filtered_speeds) / len(filtered_speeds)
    else:
        ctx.avg_speed_kmh = 0.0
        ctx.avg_speed_px_s = 0.0
    if raw_px_speeds and ctx.speed_unit == 'kmh':
        ctx.avg_speed_px_s = sum(raw_px_speeds) / len(raw_px_speeds)
    return annotated_frame, speed_rows

def dynamic_enhance(frame):
    # 1. Analisis Karakteristik Frame (Mempelajari Kamera)
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    
    # Mengukur kontras (standar deviasi intensitas piksel)
    contrast = np.std(gray)
    
    # Mengukur tingkat keburaman/ketajaman (varians dari Laplacian)
    laplacian_var = cv2.Laplacian(gray, cv2.CV_64F).var()
    
    # 2. AUTO CLAHE (Pencerahan & Kontras)
    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    
    # Menentukan seberapa kuat efek pencerahan berdasarkan kontras saat ini
    if contrast < 35:
        clip_limit = 1.0
    elif contrast < 55:
        clip_limit = 0.8
    elif contrast < 75:
        clip_limit = 0.5
    else:
        clip_limit = 0.3
        
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(8,8))
    cl = clahe.apply(l)
    
    limg = cv2.merge((cl,a,b))
    enhanced_frame = cv2.cvtColor(limg, cv2.COLOR_LAB2BGR)
    
    # 3. AUTO SHARPENING (Penajaman)
    # Jika gambar buram (laplacian_var rendah), kita pertajam
    if laplacian_var < 100:
        # Sangat buram -> Penajaman tingkat tinggi
        kernel = np.array([[0,-1,0], [-1,5,-1], [0,-1,0]])
        enhanced_frame = cv2.filter2D(enhanced_frame, -1, kernel)
    elif laplacian_var < 250:
        # Sedikit buram -> Penajaman tingkat menengah/halus
        kernel = np.array([[0,-1,0], [-1,5,-1], [0,-1,0]])
        enhanced_frame = cv2.filter2D(enhanced_frame, -1, kernel)
        
    return enhanced_frame

def inference_worker(ctx: StreamContext):
    logger.info(f"[{ctx.stream_id}] Starting inference worker...")
    
    while not ctx.stop_event.is_set():
        try:
            item = ctx.frame_queue.get(timeout=1)
            if isinstance(item, tuple) and len(item) == 2:
                frame, t_capture = item
            else:
                frame, t_capture = item, time.time()
            
            # Terapkan Dynamic Enhancement jika diaktifkan secara global
            if GLOBAL_CONFIG.get('auto_enhance', False):
                frame = dynamic_enhance(frame)
            
            now = datetime.now()
            if now.hour != ctx.current_hour:
                ctx.detection_count.clear()
                ctx.tracked_ids.clear()
                ctx.track_start_times.clear()
                ctx.track_start_positions.clear()
                ctx.speed_tracks.clear()
                ctx.traffic_candidate = None
                ctx.current_hour = now.hour

            speed_rows = []
            with model_lock:
                current_model = get_or_load_model(ctx.config['model_name'])
                # YOLO inference logic
                if ctx.config['tracker_type'] == 'bytetrack':
                    results = current_model.track(
                        source=frame,
                        conf=ctx.config['conf_threshold'],
                        iou=ctx.config['iou_threshold'],
                        imgsz=ctx.config['imgsz'],
                        tracker=TRACKER,
                        device=inference_device(ctx.config['model_name']),
                        classes=ctx.config['filter_classes'],
                        persist=True,
                        half=_CUDA_AVAILABLE,
                        verbose=False
                    )
                    annotated_frame, speed_rows = render_detections(ctx, frame, results, t_capture=t_capture)
                elif ctx.config['tracker_type'] == 'deepsort' and DEEPSORT_AVAILABLE and ctx.deepsort_tracker is not None:
                    results = current_model.predict(
                        source=frame,
                        conf=ctx.config['conf_threshold'],
                        iou=ctx.config['iou_threshold'],
                        imgsz=ctx.config['imgsz'],
                        device=inference_device(ctx.config['model_name']),
                        classes=ctx.config['filter_classes'],
                        half=_CUDA_AVAILABLE,
                        verbose=False
                    )
                    bbs = []
                    if results and len(results) > 0 and results[0].boxes is not None:
                        for box in results[0].boxes:
                            x1, y1, x2, y2 = box.xyxy[0].tolist()
                            w = x2 - x1
                            h = y2 - y1
                            bbs.append(([x1, y1, w, h], float(box.conf[0]), int(box.cls[0])))
                    tracks = ctx.deepsort_tracker.update_tracks(bbs, frame=frame)
                    annotated_frame, speed_rows = render_detections(ctx, frame, results, tracks=tracks, t_capture=t_capture)
                else:
                    results = current_model.predict(
                        source=frame,
                        conf=ctx.config['conf_threshold'],
                        iou=ctx.config['iou_threshold'],
                        imgsz=ctx.config['imgsz'],
                        device=inference_device(ctx.config['model_name']),
                        classes=ctx.config['filter_classes'],
                        half=_CUDA_AVAILABLE,
                        verbose=False
                    )
                    annotated_frame, speed_rows = render_detections(ctx, frame, results, t_capture=t_capture)

            ctx.log_speed_rows(speed_rows)
            update_traffic_status(ctx, t_capture)


            _, buffer = cv2.imencode('.jpg', annotated_frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
            frame_base64 = base64.b64encode(buffer).decode('utf-8')
            
            total_detections = sum(ctx.detection_count.values())
            
            try:
                ctx.broadcast_queue.put({
                    'type': 'frame',
                    'stream_id': ctx.stream_id,
                    'data': frame_base64,
                    'stats': {
                        'total_detections': total_detections,
                        'class_counts': dict(ctx.detection_count),
                        'current_hour': ctx.current_hour,
                        'current_vehicle_count': ctx.current_vehicle_count,
                        'avg_speed_kmh': round(ctx.avg_speed_kmh, 2),
                        'avg_speed_px_s': round(ctx.avg_speed_px_s, 2),
                        'speed_unit': ctx.speed_unit,
                        'traffic_status': ctx.traffic_status,
                        'traffic_raw_status': ctx.traffic_raw_status
                    }
                }, block=False)
            except queue.Full:
                pass
                
        except queue.Empty:
            pass
        except Exception as e:
            logger.error(f"[{ctx.stream_id}] Inference error: {e}")

# ===== ROUTES =====

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/api/streams', methods=['GET', 'POST'])
def manage_streams():
    if request.method == 'GET':
        resp = {}
        for s_id, ctx in streams.items():
            resp[s_id] = {
                'name': ctx.config['name'],
                'is_streaming': ctx.config['is_streaming'],
                'cctv_url': ctx.config['cctv_url'],
                'source_type': ctx.config.get('source_type', 'url'),
                'tracker_type': ctx.config['tracker_type'],
                'conf_threshold': ctx.config['conf_threshold'],
                'auto_screenshot': ctx.config.get('auto_screenshot', False),
                'use_scraper': ctx.config['use_scraper'],
                'use_roi': ctx.config['use_roi'],
                'model_name': ctx.config['model_name'],
                'task_mode': ctx.config['task_mode'],
                'roi_normalized': ctx.config['roi_normalized'],
                'detect_speed_bale_padi': ctx.config.get('detect_speed_bale_padi', False),
                'detect_traffic_jam': ctx.config.get('detect_traffic_jam', False),
                'm_per_px': ctx.config.get('m_per_px'),
                'm_per_px_x': ctx.config.get('m_per_px_x'),
                'm_per_px_y': ctx.config.get('m_per_px_y'),
                'speed_filter': ctx.config.get('speed_filter', 'ema'),
                'speed_filter_tau': ctx.config.get('speed_filter_tau', 0.5),
                'speed_filter_window_s': ctx.config.get('speed_filter_window_s', 2.0),
                'speed_filter_cutoff': ctx.config.get('speed_filter_cutoff', 1.0),
                'speed_filter_fs': ctx.config.get('speed_filter_fs', 20.0),
                'speed_filter_order': ctx.config.get('speed_filter_order', 2),
                'speed_filter_hampel_window': ctx.config.get('speed_filter_hampel_window', 7),
                'speed_filter_hampel_sigma': ctx.config.get('speed_filter_hampel_sigma', 3.0),
                'speed_max_dt': ctx.config.get('speed_max_dt', 2.0),
                'traffic_debounce_s': ctx.config.get('traffic_debounce_s', 2.0),
                'traffic_slow_kmh': ctx.config.get('traffic_slow_kmh', 20.0),
                'traffic_slow_px_s': ctx.config.get('traffic_slow_px_s', 20.0),
                'enable_speed_log': ctx.config.get('enable_speed_log', True),
                'enable_traffic_log': ctx.config.get('enable_traffic_log', True),
                'log_dir': ctx.config.get('log_dir'),
                'stats': {
                    'total_detections': sum(ctx.detection_count.values()),
                    'class_counts': dict(ctx.detection_count),
                    'current_hour': ctx.current_hour,
                    'current_vehicle_count': getattr(ctx, 'current_vehicle_count', 0),
                    'avg_speed_kmh': round(getattr(ctx, 'avg_speed_kmh', 0.0), 2),
                    'avg_speed_px_s': round(getattr(ctx, 'avg_speed_px_s', 0.0), 2),
                    'speed_unit': getattr(ctx, 'speed_unit', 'px'),
                    'traffic_status': getattr(ctx, 'traffic_status', 'Tidak Aktif'),
                    'traffic_raw_status': getattr(ctx, 'traffic_raw_status', 'Tidak Aktif')
                }
            }
        return jsonify({'streams': resp, 'device': 'Intel Arc (OpenVINO)'})
    
    elif request.method == 'POST':
        data = request.json or {}
        if data.get('cctv_url', '').isdigit():
            data['source_type'] = 'device'
        s_id = str(uuid.uuid4())[:8]
        streams[s_id] = StreamContext(s_id, data)
        return jsonify({'status': 'success', 'stream_id': s_id})

@app.route('/api/global_config', methods=['GET', 'POST'])
def manage_global_config():
    if request.method == 'GET':
        return jsonify(GLOBAL_CONFIG)
    elif request.method == 'POST':
        data = request.json or {}
        if 'filter_classes' in data:
            GLOBAL_CONFIG['filter_classes'] = data['filter_classes']
            for ctx in streams.values():
                ctx.config['filter_classes'] = list(GLOBAL_CONFIG['filter_classes'])
        if 'auto_enhance' in data:
            GLOBAL_CONFIG['auto_enhance'] = bool(data['auto_enhance'])
        return jsonify({'status': 'success'})

@app.route('/api/streams/<stream_id>', methods=['DELETE'])
def delete_stream(stream_id):
    if stream_id in streams:
        ctx = streams[stream_id]
        ctx.stop_event.set()
        ctx.close_logging()
        del streams[stream_id]
        return jsonify({'status': 'success'})
    return jsonify({'status': 'error', 'message': 'Stream not found'}), 404

@app.route('/api/models', methods=['GET'])
def api_models():
    default_models = [
        'yolov8n.pt', 'yolov8s.pt', 'yolov8m.pt', 'yolov8l.pt', 'yolov8x.pt',
        'yolov8n-seg.pt', 'yolov8s-seg.pt', 'yolov8m-seg.pt',
        'yolov8n-cls.pt', 'yolov8s-cls.pt', 'yolov8m-cls.pt',
        'yolov8n-pose.pt', 'yolov8s-pose.pt', 'yolov8m-pose.pt',
        'yolov8n-obb.pt', 'yolov8s-obb.pt',
    ]
    groups = {}
    # Prefer an already converted OpenVINO directory over its .pt counterpart.
    try:
        if os.path.isdir(MODEL_DIR):
            for entry in os.listdir(MODEL_DIR):
                full = os.path.join(MODEL_DIR, entry)
                is_openvino = os.path.isdir(full) and any(f.endswith('.xml') for f in os.listdir(full))
                if is_openvino or entry.endswith('.pt'):
                    groups.setdefault(_model_stem(entry), []).append(entry)
    except OSError:
        pass
    # Keep downloadable .pt defaults available, but do not duplicate a stem that has OpenVINO.
    for model_name in default_models:
        groups.setdefault(_model_stem(model_name), []).append(model_name)

    available = []
    for entries in groups.values():
        preferred = _preferred_model_for_stem(entries)
        if preferred and preferred not in available:
            available.append(preferred)
    available.sort()
    return jsonify({'models': available})

@app.route('/api/change_model/<stream_id>', methods=['POST'])
def change_model(stream_id):
    if stream_id not in streams: return jsonify({'status': 'error'})
    ctx = streams[stream_id]
    data = request.json or {}
    requested_model = data.get('model_name')
    if not requested_model or requested_model == ctx.config['model_name']:
        return jsonify({'status': 'ignored'})
    logger.info(f"[{stream_id}] Dynamically switching model to {requested_model}...")
    try:
        # Pre-load the model to catch errors
        get_or_load_model(requested_model)
        ctx.config['model_name'] = requested_model
        return jsonify({'status': 'success', 'current_model': requested_model})
    except Exception as e:
        return jsonify({'status': 'error', 'message': str(e)}), 500

@app.route('/api/change_task/<stream_id>', methods=['POST'])
def change_task(stream_id):
    if stream_id not in streams: return jsonify({'status': 'error'})
    ctx = streams[stream_id]
    data = request.json or {}
    requested_task = data.get('task_mode')
    if requested_task:
        requested_model = find_model_for_task(requested_task)
        if requested_model is None:
            return jsonify({
                'status': 'error',
                'message': f'Tidak ada model untuk task {requested_task} di {MODEL_DIR}'
            }), 400
        try:
            get_or_load_model(requested_model)
            ctx.config['model_name'] = requested_model
            ctx.config['task_mode'] = requested_task
            logger.info(f"[{stream_id}] Task switched to {requested_task} with {requested_model}")
            return jsonify({'status': 'success', 'current_model': requested_model, 'task_mode': requested_task})
        except Exception as e:
            return jsonify({'status': 'error', 'message': str(e)}), 500
    return jsonify({'status': 'ignored'})

@app.route('/api/start_stream/<stream_id>', methods=['POST'])
def start_stream(stream_id):
    if stream_id not in streams:
        return jsonify({'status': 'error', 'message': 'Stream not found'}), 404
        
    ctx = streams[stream_id]
    if ctx.config['is_streaming']:
        return jsonify({'status': 'error', 'message': 'Stream already running'}), 400
        
    data = request.json or {}
    for key in ['source_type', 'cctv_url', 'use_scraper', 'auto_screenshot', 'tracker_type']:
        if key in data:
            ctx.config[key] = data[key]
            
    if ctx.config['tracker_type'] == 'deepsort' and DEEPSORT_AVAILABLE:
        ctx.deepsort_tracker = DeepSort(max_age=30, n_init=3)
        
    ctx.stop_event.clear()
    ctx.config['is_streaming'] = True
    ctx.start_logging()
    
    ctx.capture_thread = threading.Thread(target=frame_capture_worker, args=(ctx,), daemon=True)
    ctx.inference_thread = threading.Thread(target=inference_worker, args=(ctx,), daemon=True)
    ctx.capture_thread.start()
    ctx.inference_thread.start()
    
    return jsonify({'status': 'success', 'message': 'Stream started'})

@app.route('/api/stop_stream/<stream_id>', methods=['POST'])
def stop_stream(stream_id):
    if stream_id in streams:
        ctx = streams[stream_id]
        ctx.stop_event.set()
        ctx.config['is_streaming'] = False
        ctx.close_logging()
        return jsonify({'status': 'success', 'message': 'Stream stopped'})
    return jsonify({'status': 'error'}), 404

@app.route('/api/interact/<stream_id>', methods=['POST'])
def api_interact(stream_id):
    if stream_id in streams:
        ctx = streams[stream_id]
        if not ctx.config['use_scraper']:
            return jsonify({'status': 'ignored'})
        try:
            ctx.interaction_queue.put_nowait(request.json or {})
            return jsonify({'status': 'success'})
        except queue.Full:
            return jsonify({'status': 'error', 'message': 'Queue full'})
    return jsonify({'status': 'error'}), 404

@app.route('/api/upload_video', methods=['POST'])
def upload_video():
    if 'video' not in request.files:
        return jsonify({'status': 'error'}), 400
    file = request.files['video']
    if file:
        upload_dir = os.path.join(BASE_DIR, 'uploads')
        os.makedirs(upload_dir, exist_ok=True)
        filename = "uploaded_" + file.filename
        filepath = os.path.join(upload_dir, filename)
        file.save(filepath)
        return jsonify({'status': 'success', 'filepath': filepath})
    return jsonify({'status': 'error'}), 400

@app.route('/api/config/<stream_id>', methods=['POST'])
def update_config(stream_id):
    if stream_id not in streams:
        return jsonify({'status': 'error'}), 404
        
    ctx = streams[stream_id]
    data = request.json or {}
    
    if 'conf_threshold' in data:
        ctx.config['conf_threshold'] = float(data['conf_threshold'])
    if 'tracker_type' in data:
        ctx.config['tracker_type'] = data['tracker_type']
        if ctx.config['tracker_type'] == 'deepsort' and DEEPSORT_AVAILABLE:
            ctx.deepsort_tracker = DeepSort(max_age=30, n_init=3)
    if 'auto_screenshot' in data:
        ctx.config['auto_screenshot'] = data['auto_screenshot']
    if 'use_scraper' in data:
        ctx.config['use_scraper'] = data['use_scraper']
    if 'use_roi' in data:
        ctx.config['use_roi'] = data['use_roi']
    if 'roi_normalized' in data:
        ctx.config['roi_normalized'] = data['roi_normalized']
        save_all_roi()
    if 'detect_speed_bale_padi' in data:
        ctx.config['detect_speed_bale_padi'] = data['detect_speed_bale_padi']
    if 'detect_traffic_jam' in data:
        ctx.config['detect_traffic_jam'] = data['detect_traffic_jam']
    for key in ['speed_filter', 'speed_filter_tau', 'speed_filter_window_s',
                'speed_filter_cutoff', 'speed_filter_fs', 'speed_filter_order',
                'speed_filter_hampel_window', 'speed_filter_hampel_sigma',
                'speed_max_dt', 'm_per_px', 'm_per_px_x', 'm_per_px_y',
                'traffic_debounce_s', 'traffic_slow_kmh', 'traffic_slow_px_s']:
        if key in data:
            ctx.config[key] = data[key]
    if 'speed_filter_tau' in data:
        ctx.config['speed_filter_tau'] = float(data['speed_filter_tau'])
    if 'speed_filter_window_s' in data:
        ctx.config['speed_filter_window_s'] = float(data['speed_filter_window_s'])
    if 'speed_filter_cutoff' in data:
        ctx.config['speed_filter_cutoff'] = float(data['speed_filter_cutoff'])
    if 'speed_filter_fs' in data:
        ctx.config['speed_filter_fs'] = float(data['speed_filter_fs'])
    if 'speed_filter_order' in data:
        ctx.config['speed_filter_order'] = int(data['speed_filter_order'])
    if 'speed_filter_hampel_window' in data:
        ctx.config['speed_filter_hampel_window'] = int(data['speed_filter_hampel_window'])
    if 'speed_filter_hampel_sigma' in data:
        ctx.config['speed_filter_hampel_sigma'] = float(data['speed_filter_hampel_sigma'])
    if 'speed_max_dt' in data:
        ctx.config['speed_max_dt'] = float(data['speed_max_dt'])
    if 'traffic_debounce_s' in data:
        ctx.config['traffic_debounce_s'] = float(data['traffic_debounce_s'])
    if 'traffic_slow_kmh' in data:
        ctx.config['traffic_slow_kmh'] = float(data['traffic_slow_kmh'])
    if 'traffic_slow_px_s' in data:
        ctx.config['traffic_slow_px_s'] = float(data['traffic_slow_px_s'])
    if 'enable_speed_log' in data:
        ctx.config['enable_speed_log'] = bool(data['enable_speed_log'])
        if not ctx.config['enable_speed_log'] and ctx.speed_logger is not None:
            ctx.speed_logger.close()
            ctx.speed_logger = None
        elif ctx.config['enable_speed_log'] and ctx.config.get('is_streaming') and ctx.speed_logger is None:
            ctx.speed_logger = SpeedLogger(ctx.stream_id, ctx.config['log_dir'])
    if 'enable_traffic_log' in data:
        ctx.config['enable_traffic_log'] = bool(data['enable_traffic_log'])
        if not ctx.config['enable_traffic_log'] and ctx.traffic_logger is not None:
            ctx.traffic_logger.close()
            ctx.traffic_logger = None
        elif ctx.config['enable_traffic_log'] and ctx.config.get('is_streaming') and ctx.traffic_logger is None:
            ctx.traffic_logger = TrafficLogger(ctx.stream_id, ctx.config['log_dir'])
    if 'log_dir' in data:
        ctx.config['log_dir'] = data['log_dir']
    if any(key in data for key in ('speed_filter', 'speed_filter_tau', 'speed_filter_window_s',
                                   'speed_filter_cutoff', 'speed_filter_fs', 'speed_filter_order',
                                   'speed_filter_hampel_window', 'speed_filter_hampel_sigma',
                                   'm_per_px', 'm_per_px_x', 'm_per_px_y')):
        ctx.speed_tracks.clear()
        
    return jsonify({'status': 'success'})

@app.route('/video_feed/<stream_id>')
def video_feed(stream_id):
    if stream_id not in streams:
        return Response("Stream not found", status=404)
        
    ctx = streams[stream_id]
    
    def generate():
        while ctx.config['is_streaming'] or not ctx.stop_event.is_set():
            try:
                frame_data = ctx.broadcast_queue.get(timeout=1.0)
                if frame_data and frame_data.get('type') == 'frame':
                    frame_bytes = base64.b64decode(frame_data['data'])
                    yield (b'--frame\r\n'
                           b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')
            except queue.Empty:
                pass
            except Exception as e:
                break
                
    if not ctx.config['is_streaming']:
        return Response("Stream not started", status=400)
    return Response(generate(), mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/api/get_frame/<stream_id>')
def get_frame(stream_id):
    if stream_id in streams:
        try:
            frame_data = streams[stream_id].broadcast_queue.get(timeout=1.0)
            return jsonify(frame_data)
        except queue.Empty:
            return jsonify({'type': 'no_frame'}), 204
    return jsonify({'status': 'error'}), 404

if __name__ == '__main__':
    logger.info("Starting Multi-Camera YOLOv8 Web App on Port 5000...")
    app.run(host='0.0.0.0', port=5000, debug=False, threaded=True)
