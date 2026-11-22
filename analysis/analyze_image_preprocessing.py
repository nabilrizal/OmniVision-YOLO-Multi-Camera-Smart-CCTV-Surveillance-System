import argparse
import csv
import json
import os

import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import ndimage

from dsp_common import save_json

MODEL_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "models")


def psnr(a, b):
    a = a.astype(np.float64)
    b = b.astype(np.float64)
    mse = np.mean((a - b) ** 2)
    if mse <= 1e-12:
        return float("inf")
    return float(10.0 * np.log10((255.0 ** 2) / mse))


def ssim_gray(a, b):
    a = a.astype(np.float64)
    b = b.astype(np.float64)
    if a.shape != b.shape:
        raise ValueError("SSIM inputs must have the same shape")
    c1 = (0.01 * 255.0) ** 2
    c2 = (0.03 * 255.0) ** 2
    mu_a = ndimage.gaussian_filter(a, 1.5)
    mu_b = ndimage.gaussian_filter(b, 1.5)
    sigma_a2 = ndimage.gaussian_filter(a * a, 1.5) - mu_a * mu_a
    sigma_b2 = ndimage.gaussian_filter(b * b, 1.5) - mu_b * mu_b
    sigma_ab = ndimage.gaussian_filter(a * b, 1.5) - mu_a * mu_b
    numerator = (2 * mu_a * mu_b + c1) * (2 * sigma_ab + c2)
    denominator = (mu_a * mu_a + mu_b * mu_b + c1) * (sigma_a2 + sigma_b2 + c2)
    return float(np.mean(numerator / np.maximum(denominator, 1e-12)))


def fft2_log(gray):
    f = np.fft.fftshift(np.fft.fft2(gray.astype(np.float64)))
    return np.log1p(np.abs(f))


def make_kernels():
    return {
        "identity": np.array([[0, 0, 0], [0, 1, 0], [0, 0, 0]], dtype=np.float32),
        "box_3x3": np.ones((3, 3), dtype=np.float32) / 9.0,
        "gaussian_5x5": np.array([
            [1, 4, 6, 4, 1],
            [4, 16, 24, 16, 4],
            [6, 24, 36, 24, 6],
            [4, 16, 24, 16, 4],
            [1, 4, 6, 4, 1],
        ], dtype=np.float32) / 256.0,
        "sharpen": np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]], dtype=np.float32),
        "sobel_x": np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=np.float32),
        "sobel_y": np.array([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=np.float32),
        "laplacian": np.array([[0, 1, 0], [1, -4, 1], [0, 1, 0]], dtype=np.float32),
    }


def apply_clahe(gray, clip_limit):
    clahe = cv2.createCLAHE(clipLimit=float(clip_limit), tileGridSize=(8, 8))
    return clahe.apply(gray)


def run_detection(model, image):
    try:
        results = model.predict(source=image, verbose=False)
        if not results or results[0].boxes is None:
            return 0, 0.0
        boxes = results[0].boxes
        confs = boxes.conf.cpu().numpy() if hasattr(boxes.conf, "cpu") else np.asarray(boxes.conf)
        return int(len(boxes)), float(np.mean(confs)) if len(confs) else 0.0
    except Exception as exc:
        return -1, 0.0


def main():
    parser = argparse.ArgumentParser(description="Analyze image preprocessing: kernels, CLAHE, spectra, PSNR/SSIM, detection impact.")
    parser.add_argument("--image", default=None, help="Input image path; defaults to ultralytics bus.jpg")
    parser.add_argument("--model", default=os.path.join(MODEL_DIR, "yolov8n.pt"))
    parser.add_argument("--outdir", default=os.path.join(os.path.dirname(__file__), "output"))
    parser.add_argument("--no-detect", action="store_true")
    args = parser.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    image_path = args.image
    if image_path is None:
        candidate = r"D:\Workspace\Yolo\yolo-arc\Lib\site-packages\ultralytics\assets\bus.jpg"
        if os.path.exists(candidate):
            image_path = candidate
        else:
            image_path = None

    if image_path is not None and os.path.exists(image_path):
        original = cv2.imread(image_path)
    else:
        original = np.zeros((480, 640, 3), dtype=np.uint8)
        cv2.rectangle(original, (120, 120), (520, 360), (200, 200, 200), -1)
        cv2.circle(original, (320, 240), 80, (80, 80, 80), -1)
        image_path = "synthetic"

    if original is None:
        raise SystemExit(f"Cannot read image: {image_path}")

    original = cv2.resize(original, (640, 480))
    gray = cv2.cvtColor(original, cv2.COLOR_BGR2GRAY)

    kernels = make_kernels()
    kernel_results = {}
    for name, kernel in kernels.items():
        filtered = cv2.filter2D(original, -1, kernel)
        kernel_results[name] = filtered
        cv2.imwrite(os.path.join(args.outdir, f"kernel_{name}.png"), filtered)

    clahe_levels = {}
    for clip in (1.0, 2.0, 4.0):
        enhanced_gray = apply_clahe(gray, clip)
        enhanced_bgr = cv2.cvtColor(enhanced_gray, cv2.COLOR_GRAY2BGR)
        sharpened = cv2.filter2D(enhanced_bgr, -1, kernels["sharpen"])
        clahe_levels[f"clahe_clip{clip:g}"] = enhanced_bgr
        clahe_levels[f"clahe_clip{clip:g}_sharpen"] = sharpened
        cv2.imwrite(os.path.join(args.outdir, f"clahe_clip{clip:g}.png"), enhanced_bgr)
        cv2.imwrite(os.path.join(args.outdir, f"clahe_clip{clip:g}_sharpen.png"), sharpened)

    metrics = []
    for name, image in kernel_results.items():
        g = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        metrics.append({
            "method": f"kernel_{name}",
            "psnr_db": psnr(gray, g),
            "ssim": ssim_gray(gray, g),
        })
    for name, image in clahe_levels.items():
        g = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        metrics.append({
            "method": name,
            "psnr_db": psnr(gray, g),
            "ssim": ssim_gray(gray, g),
        })

    with open(os.path.join(args.outdir, "image_preprocessing_metrics.csv"), "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["method", "psnr_db", "ssim"])
        writer.writeheader()
        for row in metrics:
            writer.writerow(row)

    fig, axes = plt.subplots(2, 4, figsize=(14, 7))
    axes = axes.ravel()
    axes[0].imshow(cv2.cvtColor(original, cv2.COLOR_BGR2RGB))
    axes[0].set_title("original")
    for ax, (name, image) in zip(axes[1:], list(kernel_results.items())[:7]):
        ax.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        ax.set_title(name)
    for ax in axes:
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(os.path.join(args.outdir, "image_kernels.png"), dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    axes[0].imshow(fft2_log(gray), cmap="magma")
    axes[0].set_title("FFT2 original")
    enhanced_gray = apply_clahe(gray, 2.0)
    axes[1].imshow(fft2_log(enhanced_gray), cmap="magma")
    axes[1].set_title("FFT2 CLAHE clip=2")
    axes[2].imshow(fft2_log(cv2.filter2D(enhanced_gray, -1, kernels["sharpen"])), cmap="magma")
    axes[2].set_title("FFT2 CLAHE+sharpen")
    for ax in axes:
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(os.path.join(args.outdir, "image_fft2.png"), dpi=150)
    plt.close(fig)

    detection_rows = []
    if not args.no_detect and os.path.exists(args.model):
        try:
            from ultralytics import YOLO
            model = YOLO(args.model)
            orig_count, orig_conf = run_detection(model, original)
            for name, image in [("original", original)] + list(clahe_levels.items()):
                count, conf = run_detection(model, image)
                detection_rows.append({
                    "image": name,
                    "detections": count,
                    "mean_confidence": round(conf, 4),
                })
        except Exception as exc:
            detection_rows.append({"image": "error", "detections": -1, "mean_confidence": 0.0, "error": str(exc)})

    if detection_rows:
        with open(os.path.join(args.outdir, "image_detection_impact.csv"), "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=["image", "detections", "mean_confidence"])
            writer.writeheader()
            for row in detection_rows:
                writer.writerow({k: row.get(k) for k in ["image", "detections", "mean_confidence"]})

    save_json(os.path.join(args.outdir, "image_preprocessing_summary.json"), {
        "source_image": os.path.abspath(image_path) if os.path.exists(str(image_path)) else image_path,
        "image_shape": list(original.shape),
        "metrics": metrics,
        "detection_impact": detection_rows,
    })

    print(f"Image: {image_path}, shape={original.shape}")
    print(f"PSNR/SSIM rows: {len(metrics)}")
    if detection_rows:
        for row in detection_rows:
            print(f"{row['image']:28s} detections={row['detections']} mean_conf={row['mean_confidence']}")
    print(f"Outputs written to: {os.path.abspath(args.outdir)}")


if __name__ == "__main__":
    main()
