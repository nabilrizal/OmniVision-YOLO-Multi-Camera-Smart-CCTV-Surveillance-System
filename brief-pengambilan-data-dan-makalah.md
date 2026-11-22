# Brief Pengambilan Data dan Penyusunan Makalah (Sismik CCTV x PID)

Dokumen ini merangkum rencana operasional untuk menghasilkan data nyata dan
mengolahnya menjadi makalah, berdasarkan diskusi terakhir.

## 1. Tujuan

- Mengumpulkan sinyal kecepatan kendaraan dari CCTV yang dapat diakses.
- Mengolah sinyal menjadi analisis sampling, spektrum, filter FIR/IIR, dan status
  lalu lintas.
- Menyusun makalah dengan bukti kuantitatif, bukan hanya simulasi.

## 2. Kondisi Sistem Saat Ini

- Model optimal menggunakan OpenVINO (`intel:gpu`); `.pt` hanya fallback CPU.
- Dropdown model hanya menampilkan varian OpenVINO (n sampai x, detect/seg/pose/cls/obb).
- Kalibrasi default memakai nilai hardcoded Bale Padi:
  - `m_per_px_x = 20.35 / frame_width`
  - `m_per_px_y = 43.93 / frame_height`
  - label kalibrasi: `bale_padi_default`
- Kalibrasi ini dianggap hasil pengukuran dan dipakai sebagai default.
- Jika kamera lain dipakai, isi `m_per_px` atau `m_per_px_x/y` secara manual.
- Kecepatan dihitung per frame dengan `dt` riil dari timestamp capture.
- Filter online per `track_id`: EMA sadar-`dt` atau moving average berbasis waktu.
- Status lalu lintas memakai debounce untuk mengurangi flicker.
- CSV ditulis di luar `model_lock`, jadi tidak memperlambat inferensi.

## 3. Sumber Data

- URL CCTV hardcoded: Sukoharjo ZoneMinder MJPEG stream.
- Jika komputer dipindahkan ke Linux Ubuntu, gunakan URL yang sama atau file
  video hasil tangkapan yang legal.
- Jangan menyebarkan video mentah yang memuat wajah/plat nomor; gunakan data
  teragregasi untuk makalah.

## 4. Rencana Pengambilan Data

### 4.1 Jadwal yang disarankan

| Sesi | Waktu | Tujuan |
|---|---|---|
| Pagi | 06:00-08:00 | Variasi arus pagi |
| Siang | 12:00-13:00 | Kondisi siang |
| Sore/Malam | 19:00-20:00 | Kondisi malam |
| Dini hari | 00:00-01:00 | Arus rendah |

Jadwal ini dapat diulang beberapa hari untuk mendapatkan kondisi lancar dan padat.
Satu sudut kamera cukup, tetapi kondisi lalu lintas harus bervariasi.

### 4.2 Cara menjalankan di Ubuntu

1. Jalankan aplikasi sebagai service atau `screen`/`tmux`:

```bash
cd /path/to/OmniVision-YOLO-Multi-Camera-Smart-CCTV-Surveillance-System
/path/to/yolo-arc/bin/python app.py
```

2. Gunakan `cron` atau `systemd timer` untuk memanggil skrip pengambilan data:

```bash
python3 collect_scheduled.py --window morning
python3 collect_scheduled.py --window noon
python3 collect_scheduled.py --window evening
python3 collect_scheduled.py --window night
```

3. Pastikan komputer tidak tidur selama sesi pengambilan data.

### 4.3 Skrip scheduler yang direncanakan

Skrip `collect_scheduled.py` akan:

- memastikan app berjalan,
- membuat atau memakai stream dengan URL CCTV hardcoded,
- start pada jam sesi,
- stop pada jam akhir sesi,
- membiarkan logger CSV aktif otomatis,
- menyimpan ringkasan sesi.

Jika PC restart, gunakan argumen `--window` agar jadwal tidak terlewat.

## 5. Data yang Dikumpulkan

File CSV di `logs/`:

- `log_speed_<cam>_<timestamp>.csv`
- `log_traffic_<cam>_<timestamp>.csv`

Kolom utama `log_speed`:

```
t_epoch, cam_id, track_id, cls, cx_px, cy_px, dt_s, d_px,
v_raw_px_s, v_filt_px_s, v_raw_kmh, v_filt_kmh, calibration
```

Kolom utama `log_traffic`:

```
t_epoch, cam_id, status, raw_status, vehicle_count, avg_speed_kmh,
avg_speed_px_s, speed_unit, candidate_status, candidate_age_s
```

## 6. Pengolahan Data

Gunakan Python dari venv:

```bash
D:\Workspace\Yolo\yolo-arc\Scripts\python.exe analysis\analyze_speed_log.py "logs\log_speed_*.csv"
D:\Workspace\Yolo\yolo-arc\Scripts\python.exe analysis\sweep_filters.py "logs\log_speed_*.csv" --cutoff 1.0
D:\Workspace\Yolo\yolo-arc\Scripts\python.exe analysis\traffic_flicker.py "logs\log_traffic_*.csv"
D:\Workspace\Yolo\yolo-arc\Scripts\python.exe analysis\analyze_sampling_aliasing.py "logs\log_speed_*.csv"
D:\Workspace\Yolo\yolo-arc\Scripts\python.exe analysis\analyze_image_preprocessing.py
```

Parameter yang dapat masuk makalah:

- Sampling: `fs_eff_hz`, `dt_std_s`, `jitter_cv`, `dropout_pct`, Nyquist.
- Filter: `M`, `tau`, `N`, `fc`, window.
- Metrik: `RMSE`, `MAE`, variansi, delay, ripple passband, redaman stopband, stabilitas pole.
- Status lalu lintas: jumlah transisi per 10 menit sebelum dan sesudah debounce.
- Preprocessing citra: kernel, CLAHE, PSNR, SSIM, FFT 2D, dampak ke deteksi.

## 7. Penyajian Hasil untuk Makalah

- Tabel statistik sampling.
- Plot spektrum Welch/FFT dan garis Nyquist.
- Diagram pole-zero dan respons frekuensi.
- Tabel perbandingan filter dengan metrik.
- Plot kecepatan mentah vs terfilter.
- Tabel dan plot flicker status macet sebelum/sesudah.
- Tabel dampak preprocessing citra terhadap jumlah deteksi dan confidence.

Hipotesis yang diuji:

- H1: getaran kotak deteksi menambah noise yang dapat direduksi filter low-pass.
- H2: IIR memberi delay lebih kecil per tingkat penghalusan dibanding FIR orde setara.
- H3: filter menurunkan flicker status macet tanpa menunda deteksi secara berarti.

Laporkan hasil apa adanya, termasuk jika filter tidak lebih baik dari sinyal mentah.

## 8. Keterbatasan dan Mitigasi

- Akses CCTV pemerintah terbatas: gunakan data yang legal dan teragregasi.
- Budget nol: gunakan pengukuran referensi dari video, Google Earth/Maps, atau dimensi kendaraan umum.
- Kalibrasi hardcoded Bale Padi dipakai sebagai default hasil pengukuran.
- Ground truth terbatas: gunakan garis referensi di video dan catat keterbatasan.
- Satu sudut kamera: fokuskan makalah pada kondisi yang tersedia.
- Privasi: jangan sebar video mentah, laporkan data teragregasi.

## 9. Checklist

- [ ] Sesi data lancar dan padat terkumpul.
- [ ] CSV speed dan traffic tersedia.
- [ ] Statistik sampling terhitung.
- [ ] Spektrum terplot.
- [ ] H(z), pole-zero, respons frekuensi semua filter.
- [ ] Tabel metrik filter.
- [ ] Flicker status macet terukur.
- [ ] Preprocessing citra dianalisis.
- [ ] Makalah selesai dengan sitasi diverifikasi.
- [ ] Bukti submission siap.

## 12. Pre-installation Check (Zorin OS + RTX 3050)

Jalankan pengecekan ini sebelum instalasi agar tidak ada komponen yang terlewat
atau tidak cocok.

```bash
# OS dan kernel
lsb_release -a
uname -r

# GPU dan driver
lspci | grep -i nvidia
nvidia-smi

# CUDA
nvcc --version
echo $CUDA_HOME
ls /usr/local/cuda*/bin/nvcc 2>/dev/null

# Python
python3 --version
which python3
pip3 --version

# PyTorch dan CUDA
python3 -c "import torch; print('torch:', torch.__version__); print('cuda available:', torch.cuda.is_available()); print('device:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU only')"

# OpenCV
python3 -c "import cv2; print('opencv:', cv2.__version__)"

# OpenVINO (opsional)
python3 -c "import openvino; print('openvino:', openvino.__version__)" 2>/dev/null || echo "OpenVINO not installed"

# Ultralytics
python3 -c "import ultralytics; print('ultralytics:', ultralytics.__version__)"

# Ruang disk
df -h /home

# Model directory
ls -lah /path/to/models 2>/dev/null || echo "MODEL_DIR belum ada"
```

Keputusan setelah pengecekan:

- Jika `torch.cuda.is_available()` false, perbaiki driver/CUDA sebelum melanjutkan.
- Jika OpenVINO tidak ada, tidak masalah karena RTX 3050 memakai `.pt`.
- Jika model `.pt` belum ada, biarkan Ultralytics auto-download.
- Jika `MODEL_DIR` belum ada, buat folder dan set environment variable.

PC tujuan berbeda dari mesin pengembangan. Penyesuaian dilakukan di PC tujuan,
bukan di repo saat ini.

- OS: Zorin OS (Ubuntu-based).
- CPU: Intel i5-12400F.
- GPU: NVIDIA RTX 3050 8GB.
- RAM: 16GB.
- Implikasi:
  - Gunakan PyTorch CUDA, bukan OpenVINO.
  - Model optimal adalah `.pt` dengan `device="0"`.
  - OpenVINO hanya fallback/CPU jika diperlukan.
  - `MODEL_DIR` disesuaikan dengan path Linux, misalnya
    `/home/<user>/OmniVision/models` atau folder `models` di project.
  - `DEVICE` diubah ke `"0"` jika `torch.cuda.is_available()`.
  - `inference_device()` mengembalikan `"0"` untuk model `.pt`.
  - `run.bat` tidak dipakai; gunakan `run.sh` atau `systemd`.
  - Instal driver NVIDIA dan CUDA yang kompatibel dengan PyTorch.
  - `requirements.txt` tetap memakai `torch`/`torchvision` CUDA; instal manual
    sesuai versi CUDA.
  - Jika OpenVINO model juga ada, dropdown akan tetap memilih `.pt` pada mesin
    dengan CUDA.

Checklist penyesuaian di PC tujuan:

- [ ] Verifikasi `nvidia-smi`.
- [ ] Verifikasi `torch.cuda.is_available()`.
- [ ] Set `MODEL_DIR` ke path Linux yang benar.
- [ ] Pastikan model `.pt` tersedia atau biarkan auto-download.
- [ ] Ubah `DEVICE` ke `"0"` dan `inference_device()` ke CUDA.
- [ ] Buat `run.sh` atau service systemd.
- [ ] Uji satu stream dan pastikan GPU dipakai.

```bash
# Simulasi dan analisis sintetis
python analysis/run_all.py

# Data nyata
python analysis/analyze_speed_log.py "logs/log_speed_*.csv"
python analysis/sweep_filters.py "logs/log_speed_*.csv" --cutoff 1.0
python analysis/traffic_flicker.py "logs/log_traffic_*.csv"
python analysis/analyze_sampling_aliasing.py "logs/log_speed_*.csv"
python analysis/analyze_image_preprocessing.py
```
