import cv2
import time
import os
import threading
import queue
import logging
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
    from deep_sort_realtime.deepsort_tracker import DeepSort
    DEEPSORT_AVAILABLE = True
except ImportError:
    DEEPSORT_AVAILABLE = False

# Configure logging
logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(levelname)-8s — [%(threadName)s] %(message)s", datefmt="%H:%M:%S")
logger = logging.getLogger(__name__)

app = Flask(__name__)
CORS(app)

# ===== CONFIGURATION SECTION =====
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
TRAIN_ASSET_DIR = os.path.join(BASE_DIR, "train-asset")
os.makedirs(TRAIN_ASSET_DIR, exist_ok=True)

MODEL_NAME = "yolov8m.pt"
DEVICE = "0"
TRACKER = "bytetrack.yaml"

model_lock = threading.Lock()
models_pool = {}

GLOBAL_CONFIG = {
    'filter_classes': [0, 2, 3, 5, 7],
    'auto_enhance': False
}

def get_or_load_model(model_name):
    if model_name not in models_pool:
        logger.info(f"Loading YOLO model: {model_name} on device {DEVICE}")
        model = YOLO(model_name)
        try:
            model.to(DEVICE)
        except:
            pass
        models_pool[model_name] = model
    return models_pool[model_name]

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
            'model_name': config.get('model_name', 'yolov8n.pt'),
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
            'detect_traffic_jam': config.get('detect_traffic_jam', False)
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
        self.traffic_status = 'Tidak Aktif'
        
        self.capture_thread = None
        self.inference_thread = None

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
                                ctx.frame_queue.put(frame, block=False)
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
                ctx.frame_queue.put(frame, block=False)
                if ctx.config.get('source_type') == 'file':
                    time.sleep(0.03)
            except queue.Full:
                if ctx.config.get('source_type') == 'file':
                    time.sleep(0.03)
                pass
                
        if cap: cap.release()
    logger.info(f"[{ctx.stream_id}] Capture worker stopped.")

def render_detections(ctx: StreamContext, frame, results, tracks=None):
    current_model = get_or_load_model(ctx.config['model_name'])
    class_names = current_model.names
    current_vehicle_count = 0
    total_speed_px_s = 0.0
    tracked_vehicle_count = 0
    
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
            cv2.putText(annotated_frame, f"Device: {DEVICE}", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            return annotated_frame
            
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
            
            if roi_polygons:
                cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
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
            
            if cls_id in [2, 3, 5, 7]:
                current_vehicle_count += 1
                start_time = ctx.track_start_times.get(track_key, time.time())
                time_in_frame = time.time() - start_time
                if time_in_frame > 0.5:
                    start_pos = ctx.track_start_positions.get(track_key, (cx, cy))
                    dist_px = math.sqrt((cx - start_pos[0])**2 + (cy - start_pos[1])**2)
                    total_speed_px_s += dist_px / time_in_frame
                    tracked_vehicle_count += 1
            
            if track_key not in ctx.tracked_ids:
                ctx.tracked_ids.add(track_key)
                ctx.track_start_times[track_key] = time.time()
                ctx.track_start_positions[track_key] = (cx, cy)
                ctx.detection_count[cls_name] += 1
                if ctx.config['auto_screenshot']:
                    save_train_asset(frame, cls_name, track_id)
                
            color = CLASS_COLORS[cls_id % len(CLASS_COLORS)]
            cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), color, 2)
            
            start_time = ctx.track_start_times.get(track_key, time.time())
            time_in_frame = time.time() - start_time
            
            label = f"#{track_id} {cls_name} {conf:.2f}"
            if ctx.config.get('detect_speed_bale_padi') and ctx.config.get('name') == 'Simpang Bale Padi':
                start_pos = ctx.track_start_positions.get(track_key, (cx, cy))
                dx_m = (cx - start_pos[0]) * (20.35 / w)
                dy_m = (cy - start_pos[1]) * (43.93 / h)
                dist_m = math.sqrt(dx_m**2 + dy_m**2)
                speed = (dist_m / time_in_frame) * 3.6 if time_in_frame > 0.1 else 0.0
                label += f" {speed:.1f}km/h"
            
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
                
                if cls_id in [2, 3, 5, 7]:
                    current_vehicle_count += 1
                    if track_id >= 0:
                        start_time = ctx.track_start_times.get(track_key, time.time())
                        time_in_frame = time.time() - start_time
                        if time_in_frame > 0.5:
                            start_pos = ctx.track_start_positions.get(track_key, (cx, cy))
                            dist_px = math.sqrt((cx - start_pos[0])**2 + (cy - start_pos[1])**2)
                            total_speed_px_s += dist_px / time_in_frame
                            tracked_vehicle_count += 1
                if track_key not in ctx.tracked_ids:
                    ctx.tracked_ids.add(track_key)
                    ctx.track_start_times[track_key] = time.time()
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
                    start_time = ctx.track_start_times.get(track_key, time.time())
                    time_in_frame = time.time() - start_time
                    label = f"#{track_id} {cls_name} {conf:.2f}"
                    if ctx.config.get('detect_speed_bale_padi') and ctx.config.get('name') == 'Simpang Bale Padi':
                        start_pos = ctx.track_start_positions.get(track_key, (cx, cy))
                        dx_m = (cx - start_pos[0]) * (20.35 / w)
                        dy_m = (cy - start_pos[1]) * (43.93 / h)
                        dist_m = math.sqrt(dx_m**2 + dy_m**2)
                        speed = (dist_m / time_in_frame) * 3.6 if time_in_frame > 0.1 else 0.0
                        label += f" {speed:.1f}km/h"
                else:
                    label = f"{cls_name} {conf:.2f}"
                    
                (lw, lh), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
                cv2.rectangle(annotated_frame, (x1, y1 - lh - baseline - 4), (x1 + lw + 4, y1), color, -1)
                cv2.putText(annotated_frame, label, (x1 + 2, y1 - baseline - 2), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    
    cv2.putText(annotated_frame, f"Model: {ctx.config['model_name']}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    cv2.putText(annotated_frame, f"Device: {DEVICE}", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                    
    ctx.current_vehicle_count = current_vehicle_count
    ctx.avg_speed_px_s = total_speed_px_s / tracked_vehicle_count if tracked_vehicle_count > 0 else 0.0
    return annotated_frame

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
        clip_limit = 3.0 # Kontras sangat rendah (sangat pucat/berkabut/gelap)
    elif contrast < 55:
        clip_limit = 2.0 # Kontras sedang
    elif contrast < 75:
        clip_limit = 1.0 # Kontras cukup baik
    else:
        clip_limit = 0.5 # Kontras sudah sangat baik, efek seminimal mungkin
        
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(8,8))
    cl = clahe.apply(l)
    
    limg = cv2.merge((cl,a,b))
    enhanced_frame = cv2.cvtColor(limg, cv2.COLOR_LAB2BGR)
    
    # 3. AUTO SHARPENING (Penajaman)
    # Jika gambar buram (laplacian_var rendah), kita pertajam
    if laplacian_var < 100:
        # Sangat buram -> Penajaman tingkat tinggi
        kernel = np.array([[-1,-1,-1], [-1,9,-1], [-1,-1,-1]])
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
            frame = ctx.frame_queue.get(timeout=1)
            
            # Terapkan Dynamic Enhancement jika diaktifkan secara global
            if GLOBAL_CONFIG.get('auto_enhance', True):
                frame = dynamic_enhance(frame)
            
            now = datetime.now()
            if now.hour != ctx.current_hour:
                ctx.detection_count.clear()
                ctx.tracked_ids.clear()
                ctx.track_start_times.clear()
                ctx.track_start_positions.clear()
                ctx.current_hour = now.hour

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
                        device=DEVICE,
                        classes=ctx.config['filter_classes'],
                        persist=True,
                        verbose=False
                    )
                    annotated_frame = render_detections(ctx, frame, results)
                elif ctx.config['tracker_type'] == 'deepsort' and DEEPSORT_AVAILABLE and ctx.deepsort_tracker is not None:
                    results = current_model.predict(
                        source=frame,
                        conf=ctx.config['conf_threshold'],
                        iou=ctx.config['iou_threshold'],
                        imgsz=ctx.config['imgsz'],
                        device=DEVICE,
                        classes=ctx.config['filter_classes'],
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
                    annotated_frame = render_detections(ctx, frame, results, tracks=tracks)
                else:
                    results = current_model.predict(
                        source=frame,
                        conf=ctx.config['conf_threshold'],
                        iou=ctx.config['iou_threshold'],
                        imgsz=ctx.config['imgsz'],
                        device=DEVICE,
                        classes=ctx.config['filter_classes'],
                        verbose=False
                    )
                    annotated_frame = render_detections(ctx, frame, results)
            
            # Encode frame
            _, buffer = cv2.imencode('.jpg', annotated_frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
            frame_base64 = base64.b64encode(buffer).decode('utf-8')
            
            total_detections = sum(ctx.detection_count.values())
            
            if ctx.config.get('detect_traffic_jam', False):
                is_slow = False
                if ctx.current_vehicle_count > 0:
                    if ctx.avg_speed_px_s < 20.0:  # Ambang batas lambat (dalam piksel/detik)
                        is_slow = True

                if ctx.current_vehicle_count < 10:
                    ctx.traffic_status = "Lancar"
                elif ctx.current_vehicle_count < 20:
                    ctx.traffic_status = "Padat" if is_slow else "Padat Lancar"
                elif ctx.current_vehicle_count < 30:
                    ctx.traffic_status = "Macet" if is_slow else "Padat"
                elif ctx.current_vehicle_count < 40:
                    ctx.traffic_status = "Macet Total" if is_slow else "Macet"
                else:
                    ctx.traffic_status = "Macet Total"
            else:
                ctx.traffic_status = "Tidak Aktif"
            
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
                        'traffic_status': ctx.traffic_status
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
                'stats': {
                    'total_detections': sum(ctx.detection_count.values()),
                    'class_counts': dict(ctx.detection_count),
                    'current_hour': ctx.current_hour,
                    'current_vehicle_count': getattr(ctx, 'current_vehicle_count', 0),
                    'traffic_status': getattr(ctx, 'traffic_status', 'Tidak Aktif')
                }
            }
        return jsonify({'streams': resp, 'device': DEVICE})
    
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
        del streams[stream_id]
        return jsonify({'status': 'success'})
    return jsonify({'status': 'error', 'message': 'Stream not found'}), 404

@app.route('/api/models', methods=['GET'])
def api_models():
    default_models = [
        'yolov8n.pt', 'yolov8s.pt', 'yolov8m.pt', 'yolov8l.pt', 'yolov8x.pt',
        'yolov8n-seg.pt', 'yolov8s-seg.pt', 'yolov8m-seg.pt',
        'yolov8n-cls.pt', 'yolov8s-cls.pt', 'yolov8m-cls.pt',
        'yolov8n-pose.pt', 'yolov8s-pose.pt', 'yolov8m-pose.pt'
    ]
    scanned_models = []
    try:
        for file in os.listdir(BASE_DIR):
            if file.endswith('.pt') and file not in default_models:
                scanned_models.append(file)
    except Exception as e:
        pass
    return jsonify({'models': default_models + scanned_models})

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
    task_model_map = {
        'detect': 'yolov8n.pt',
        'segment': 'yolov8n-seg.pt',
        'classify': 'yolov8n-cls.pt',
        'pose': 'yolov8n-pose.pt'
    }
    if requested_task in task_model_map:
        requested_model = task_model_map[requested_task]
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
    app.run(host='0.0.0.0', port=5000, debug=True, threaded=True)
