# 📖 YOLOv8 Multi-Camera Intelligent Monitor - Project Documentation

Dokumen ini disusun sebagai rujukan komprehensif terkait rancang bangun, logika algoritma, arsitektur sistem, struktur berkas, hingga panduan pemeliharaan dari aplikasi **YOLOv8 Multi-Camera Intelligent Monitor**. Dokumentasi ini dirancang agar dapat memenuhi kebutuhan penulisan laporan/tugas akhir akademis, sekaligus menjadi buku panduan lengkap saat proyek dialihkelolakan (*handoff*) ke pengembang lain.

---

## Table of Contents

1. [Project Overview](#project-overview)
2. [Tech Stack](#tech-stack)
3. [Architecture](#architecture)
4. [Data Management](#data-management)
5. [API Endpoints](#api-endpoints)
6. [System Features & Resilience](#system-features--resilience)
7. [Project Structure](#project-structure)
8. [Setup & Development](#setup--development)
9. [Deployment](#deployment)
10. [Common Issues & Solutions](#common-issues--solutions)
11. [Development Workflow](#development-workflow)

---

## Project Overview

Aplikasi ini adalah sistem pemantauan cerdas berbasis web (*Web-based Dashboard*) yang dirancang untuk menjalankan model _Deep Learning_ **Ultralytics YOLOv8** pada beberapa aliran video CCTV secara bersamaan (paralel).

### Fitur Fungsionalitas Utama:
1. **Multi-Stream Processing:** Kemampuan memproses lebih dari satu URL RTSP/HTTP atau perangkat kamera fisik secara simultan dalam satu antarmuka *grid*.
2. **Dynamic Task & Model Allocation:** Mendukung pergantian *Task Mode* (Detection, Segmentation, Classification, Pose) dan pemuatan bobot model (mis. `yolov8n.pt`, `yolov8s-seg.pt`) secara instan dan dinamis, secara mandiri untuk tiap-tiap kamera tanpa interupsi.
3. **Multi-Tracker Support:** Menyediakan opsi algoritma pelacakan objek, yaitu pelacak bawaan **YOLO ByteTrack** dan algoritma eksternal **DeepSORT**.
4. **Playwright Web Scraper:** Sistem cerdas berbasis *headless browser* Chromium untuk mengekstrak bingkai video dari CCTV publik yang dienkripsi/dilindungi oleh elemen HTML5 Canvas/HLS di halaman web, melewati batasan *OpenCV VideoCapture* konvensional.
5. **Region of Interest (ROI) Mapping:** Fitur pembatasan area deteksi presisi menggunakan gambar poligon matematis di sisi klien (UI) yang ditarik ukurannya secara dinamis dan diproyeksikan ke skala resolusi asli di sisi peladen (*backend*).
6. **Automated Dataset Gathering (Auto-Screenshot):** Fitur panen aset (*asset harvesting*) yang otomatis mengisolasi dan menyimpan gambar kendaraan/objek beserta riwayat deteksinya ketika objek dilacak pertama kali, guna memperkaya basis data pelatihan AI di masa depan.
7. **Contextual UI Controls:** Panel kendali cerdas (*Confidence, Tracker, ROI*) yang otomatis menargetkan instruksi modifikasi hanya pada kamera yang sedang disorot/dipilih pengguna.
8. **Global Object Filtering:** Filter kelas terpusat (Person, Car, Motorcycle, Bus, Truck) yang dapat diaktifkan/dinonaktifkan secara global untuk membatasi fokus deteksi, penghitungan statistik, dan pemanenan dataset di seluruh kamera secara serentak.
9. **Global Auto Enhance:** Fitur pencerahan (CLAHE) dan penajaman otomatis untuk memulihkan kualitas CCTV redup yang dapat dikendalikan melalui pengaturan global.
10. **Speed Estimation (Bale Padi):** Implementasi komputasi rasio jarak dunia nyata ke piksel untuk menghitung estimasi kecepatan (km/h) objek pada pandangan CCTV khusus (Simpang Bale Padi).
11. **Traffic Jam Detection (Early access):** Fitur analitik terpadu untuk mendeteksi status kemacetan jalan (Lancar hingga Macet Total) secara seketika berdasarkan kepadatan jumlah kendaraan dan analisis estimasi kecepatan laju (*average movement speed*) seluruh objek yang dilacak.
12. **DSP Speed Logging:** Kecepatan per frame dihitung dari timestamp capture (`d/dt`), difilter secara online (EMA sadar `dt` atau moving average berbasis waktu), lalu ditulis ke CSV bersama kecepatan mentah dan hasil filter.
13. **Debounced Traffic Status:** Status lalu lintas mentah dan status setelah debounce ditulis terpisah ke CSV, sehingga jumlah flicker sebelum/sesudah debounce dapat diukur secara offline.

---

## Tech Stack

### Backend

| Layer | Technology | Version | Purpose |
|-------|-----------|---------|---------|
| **Runtime** | Python | 3.8+ | Bahasa pemrograman utama |
| **Framework** | Flask | Latest | Web server & API routing |
| **AI Model** | Ultralytics YOLO | v8 | Inferensi deteksi objek/pose/segmentasi |
| **Computer Vision** | OpenCV | Latest | Pemrosesan citra & ekstraksi RTSP |
| **Tracking** | DeepSORT | Realtime | Algoritma pelacakan objek eksternal |
| **Acceleration** | OpenVINO | 2024.4 | Inferensi Intel Arc GPU / CPU |
| **DSP Analysis** | SciPy & Matplotlib | Latest | Analisis sampling, filter, spektrum, dan flicker |
| **Web Scraper** | Playwright | Latest | Ekstraksi frame dari web terenkripsi |
| **Concurrency** | Threading | Built-in | Pemrosesan multi-kamera paralel |

### Frontend

| Layer | Technology | Version | Purpose |
|-------|-----------|---------|---------|
| **Markup** | HTML5 | - | Struktur DOM antarmuka |
| **Styling** | CSS3 | - | CSS Grid responsif & Ilusi Fullscreen |
| **Logic** | Vanilla JS | ES6+ | State management & API Polling |
| **Rendering** | Canvas API | - | Menggambar poligon ROI & overlay |

---

## Architecture

Aplikasi ini menggunakan pola arsitektur **Client-Server** dengan pola komunikasi **Producer-Consumer** yang dipisahkan berlapis melalui antrean berbasis *thread* (utas).

### System Architecture Diagram

```mermaid
graph TD
    subgraph Frontend [Browser Client]
        UI[Antarmuka CSS Grid]
        JS[Logika app.js & Polling]
        Canvas[Canvas Overlay ROI]
    end

    subgraph Backend [Flask Server app.py]
        API[API Endpoints API/Streams]
        
        subgraph StreamContext_1 [Konteks Kamera 1]
            FQ1[(Frame Queue)]
            BQ1[(Broadcast Queue)]
            CW1(Capture Worker)
            IW1(Inference Worker)
        end
        
        subgraph StreamContext_N [Konteks Kamera N]
            FQN[(Frame Queue)]
            BQN[(Broadcast Queue)]
            CWN(Capture Worker)
            IWN(Inference Worker)
        end

        YOLO[Model YOLOv8 & Pool]
        Lock((Global Thread Lock))
    end

    %% Data Flow
    JS -- Polling HTTP GET --> API
    API -- State JSON --> JS
    UI -- Toggle Control --> API
    
    CW1 -- Menulis Raw Frame --> FQ1
    FQ1 -- Membaca Raw Frame --> IW1
    IW1 -- Berbagi Akses Model --> Lock
    Lock -- Mengunci & Eksekusi --> YOLO
    YOLO -- Mengembalikan Bounding Box --> IW1
    IW1 -- Frame + Anotasi Base64 --> BQ1
    BQ1 -- MJPEG Stream --> UI
```

### Modul Backend (`app.py`) - Logika & Proses Terperinci

*Backend* menggunakan *Python Flask* yang disisipi dengan teknik multi-utas bawaan `threading` dan antrean lintas-utas `queue`.

**1. Isolasi Konteks State (`StreamContext`)**
Tidak seperti arsitektur global konvensional, aplikasi mampu menangani multikamera dengan membungkus parameter setiap kamera ke dalam satu *Class* `StreamContext` dan menyimpannya di _Dictionary_ `streams`.
- **`config`**: Menampung URL, nama model independen, *task_mode*, status sakelar (ROI, Scraper, Screenshot), tingkat kepercayaan, dan tipe pelacak.
- **`frame_queue` (maxsize=3)**: Bertindak sebagai *buffer* peredam penjemput gambar. Batas ukuran maksimal 3 diciptakan secara sengaja: saat memori meluap akibat model AI belum selesai memproses, sistem akan membuang (*drop*) gambar masuk demi menjaga gambar selalu relevan/terkini, mencegah latensi waktu merangkak naik (gejala *delay*).
- **`broadcast_queue` (maxsize=10)**: Menampung gambar beranotasi berformat JPEG *Bytes* yang siap ditarik oleh *browser* HTML.

**2. Ekstraksi Bingkai Video (`frame_capture_worker`)**
Thread ini bertindak sebagai **Producer**. 
- **Mode OpenCV Asli:** Menggunakan `cv2.VideoCapture()`. Otomatis mengidentifikasi apakah URL merupakan rujukan HTTP, jalur RTSP, ataupun angka `0` (Kamera Perangkat Fisik / Webcam Lokal).
- **Mode Scraper Terisolasi:** Memanggil `sync_playwright()`. *Thread* akan menjalankan *browser* Chromium tak berwujud, mengunjungi URL CCTV, menunggu sesi termuat, secara periodik mengambil layar (`page.screenshot()`), dan menerjemahkannya kembali dari susunan *bytes* JPG ke representasi *Numpy Array* menggunakan `cv2.imdecode` agar dapat "dicerna" oleh model AI. Terdapat `interaction_queue` yang secara cerdas menduplikasi koordinat klik pengguna di layar web dan mereplikanya ke sistem DOM *headless browser* Playwright.

**3. Inferensi dan Deteksi Objek (`inference_worker`)**
Bertindak sebagai **Consumer**, mengonsumsi sumber daya secara komputasional.
1. **Model Pooling (`get_or_load_model()`):** Penerapan *Singleton Design Pattern* berindeks kamus. Sebelum memproses, sistem memastikan model AI yang dipilih (mis. `yolov8n-seg.pt`) termuat dalam memori CUDA. Jika kamera A dan B menuntut model yang identik, keduanya merujuk ke blok memori model yang sama (efisiensi VRAM).
2. **Penguncian OOM (`with model_lock:`):** CUDA tidak dirancang untuk menangani manipulasi tensor dari beberapa utas OS secara asinkron tanpa konfigurasi grafis *multi-context*. Menghindari tabrakan komputasi memori, kunci utas (Thread Lock) diaktifkan. Inferensi kamera dijalankan bergantian sepersekian detik secara sekuesial.
3. **Penyaringan Region of Interest (ROI):** Jika *ROI Inclusion* aktif, letak geometris kotak deteksi `(cx, cy)` diuji dalam batas limit poligon matematika `cv2.pointPolygonTest`. Objek di luar batas dibuang dan ditiadakan dari perhitungan.

**4. Pencatatan dan Statistik Jejak (*Tracking & Counting*)**
- Menggunakan pendekatan unik pengikatan *Tuple Tuple-Hash*: `track_key = (cls_name, track_id)`.
- Jika `tracker='off'`, sistem memalsukan ID menjadi `-1` dan memastikan tangkapan layar `auto-screenshot` diizinkan setidaknya SATU kali untuk seluruh basis kelas objek demi mencegah spam penulisan kandar penyimpanan.
- Siklus RAM *Garbage Collection*: Perbedaan nilai variabel waktu OS `datetime.now().hour` dan variabel sesi per-kamera akan menyulut fungsi `clear()` untuk membongkar tumpukan struktur data ID Objek dan menihilkan ulang `detection_count`. Metode esensial guna merawat ketahanan sistem 24/7.

### Modul Frontend (`app.js` & `index.html`) - Logika & Proses Terperinci

Alih-alih menggunakan pustaka persisten Socket.IO/WebSockets yang berat, antarmuka klien dirancang sebagai **RESTful Stateless Client** dengan mekanisme manipulasi DOM.

**1. Polling HTTP Loop**
Fungsi `fetchStreams()` melempar panggil *HTTP GET* ke rute `/api/streams` dalam jeda waktu 2000 milidetik. Berbasis struktur JSON hasil panggil ulang, fungsi ini mengeksekusi operasi `document.createElement()` ketika entitas baru ditambahkan dan menyinkronisasi metrik statistik (Total Detections) untuk disuguhkan ke pengguna tanpa proses *Page Reload*. Komponen konfigurasi di panel kiri beradaptasi murni membaca *state* yang terkait ke rujukan variabel `selectedStreamId`.

**2. Akurasi Mutlak Pemetaan ROI & Manipulasi Layar CSS**
Faktor krusial antarmuka adalah akurasi tata gambar batas pelacakan.
1. CSS *Rule* untuk *Canvas overlay* membuang sifat interupsi aslinya; *event listener* pada *Canvas* mengalkulasi nilai koordinat penuding tetikus (Mouse XY) direlasikan secara proporsional oleh ukuran kanvas seketika (`clientX - rect.left / rect.width`). Sistem menghasilkan rasio pelampungan (*Float Normalization*) bernilai `0.00` hingga `1.00`.
2. Di saat memasuki layar raksasa (*Fullscreen*), sistem menginjeksi rekayasa kalkulasi rasio absolut `max-width: calc(100vh * 16 / 9)` dan `max-height: calc(100vw * 9 / 16)` dipadu dengan bingkai berjejal *cover box-shadow 100vmax black*. Konstruksi ini menetralisir penggeseran piksel murni, yang menjadikan desimal normalisasi di atas tidak memiliki celah toleransi kerusakan saat direpresentasikan di ujung pengalian matematis server (resolusi bawaan OpenCV Backend).

---

## Data Management

### 1. ROI Data (`roi_multi.json`)
Sistem menyimpan koordinat Region of Interest per-kamera dalam format persisten JSON.
Koordinat disimpan dalam bentuk rasio *floating point* (0.00 hingga 1.00) agar resisten terhadap perubahan resolusi kamera.

### 2. Auto-Screenshot Assets (`train-asset/`)
Gambar ekstraksi dari mode penangkap gambar dienkapsulasi dengan gaya nomenklatur:
`vehicle_[nama_kelas]_[ID_lacak]_[TahunBulanHari]_[JamMenitDetik]_[Mikrodetik].jpg`

---

## API Endpoints

Aplikasi mengandalkan REST API untuk berkomunikasi antar frontend dan backend.

| Method | Endpoint | Purpose | Payload / Behavior |
|--------|----------|---------|--------------------|
| GET | `/api/streams` | Dapatkan status seluruh CCTV | Mengembalikan JSON statistik & config |
| POST | `/api/streams` | Tambah kamera baru | `{ name: "...", cctv_url: "..." }` |
| DELETE | `/api/streams/<id>` | Hapus kamera | Membunuh thread dan hapus state |
| GET | `/api/models` | List model tersedia | Mencari file `.pt` di direktori |
| POST | `/api/change_model/<id>`| Ubah bobot AI model | `{ model_name: "yolov8m.pt" }` |
| POST | `/api/change_task/<id>` | Ubah mode Task YOLO | `{ task_mode: "segment" }` |
| POST | `/api/start_stream/<id>` | Mulai capture & inference| Menjalankan *worker threads* |
| POST | `/api/stop_stream/<id>` | Hentikan proses kamera | Menghentikan *worker threads* |
| POST | `/api/interact/<id>` | Kontrol Playwright | `{ type: "click", x: 10, y: 10 }` |
| POST | `/api/config/<id>` | Update konfigurasi | `{ conf_threshold: 0.5, use_roi: true }` |
| GET/POST | `/api/global_config` | Konfigurasi Global | Kelola filter kelas objek serentak `GLOBAL_CONFIG` |
| GET | `/video_feed/<id>` | Aliran video | Rute khusus *Multipart MJPEG Stream* |

---

## System Features & Resilience

### 1. Memory Leak Prevention
Variabel siklus waktu OS memantau pergeseran jam (`datetime.now().hour`). Jika jam berubah, fungsi akan membongkar tumpukan struktur data ID pelacakan memori *tracked_ids*, mereset `detection_count`. Esensial untuk ketahanan 24/7.

### 2. Thread Safety & CUDA Optimization
Penerapan *Singleton Design Pattern* berindeks kamus untuk model AI memastikan model hanya dimuat sekali di memori VRAM. Kunci utas (Thread Lock) menghentikan tabrakan manipulasi tensor saat multi-kamera mencoba inferensi secara bersamaan di GPU tunggal.

### 3. Stateless REST Polling
Sistem tidak menggunakan WebSocket untuk menghindari overhead memori. Sinkronisasi *State* berjalan melalui *HTTP GET Polling* murni, menjaga *Browser Memory* tetap ringan meski dibiarkan berhari-hari.

### 3. Category Filter
Sistem dapat memberikan filter terkait apa saja yang perlu di deteksi dan nantinya akan berpengaruh langsung pada global setting dan tracking yang sedang berjalan

---

## Project Structure

```text
web_cctv/
├── app.py                  # Logika utama (Flask Server, Multi-threading, YOLO Routing)
├── dsp_filters.py          # Filter online: EMA sadar dt dan moving average berbasis waktu
├── dsp_logging.py          # Penulis CSV kecepatan dan status lalu lintas
├── inference_cctv.py       # Script standalone tracking CCTV (OpenCV window)
├── run.bat                 # Launcher Windows memakai venv D:\Workspace\Yolo\yolo-arc
├── roi_multi.json          # Tempat penyimpanan koordinat ROI secara permanen per stream
├── requirements.txt        # Daftar keseluruhan dependensi pustaka Python
│
├── analysis/               # Alat offline: spektrum, perbandingan filter, flicker debounce
│   ├── analyze_speed_log.py
│   ├── simulate_filters.py
│   ├── traffic_flicker.py
│   └── output/             # Hasil analisis (diabaikan git)
│
├── logs/                   # CSV kecepatan & status lalu lintas (diabaikan git)
├── train-asset/            # Direktori otomatis tempat hasil Auto-Screenshot tersimpan
│
├── static/
│   ├── app.js              # State manager frontend, Canvas Handler, Polling System
│   └── style.css           # Desain Antarmuka, CSS Grid Responsif, CSS Ilusi Fullscreen
│
└── templates/
    └── index.html          # Kerangka DOM HTML utama dan komponen Modal/Card Sidebar
```

Model YOLO (`.pt` dan `*_openvino_model`) disimpan di luar repo, yaitu
`D:\Workspace\Yolo\models`.

---

## Setup & Development

### Prerequisites

- **Python** v3.10 (venv proyek: `D:\Workspace\Yolo\yolo-arc`)
- **Intel Arc GPU** (opsional) melalui OpenVINO; tanpa GPU tetap jalan di CPU.
- Model disimpan di `D:\Workspace\Yolo\models` (file `.pt` dan folder `*_openvino_model`).

### 1. Inisiasi Lingkungan Isolasi Python (Venv)

```powershell
# Lingkungan yang sudah dipakai proyek ini
D:\Workspace\Yolo\yolo-arc\Scripts\python.exe -m venv D:\Workspace\Yolo\yolo-arc
D:\Workspace\Yolo\yolo-arc\Scripts\activate
```

### 2. Instalasi Paket Ketergantungan Utilitas

```powershell
D:\Workspace\Yolo\yolo-arc\Scripts\python.exe -m pip install -r requirements.txt
```

Lingkungan ini memakai PyTorch CPU (`torch 2.3.1+cpu`) dan OpenVINO `2024.4.0`.
Laptop ini tidak memiliki GPU NVIDIA, jadi jangan memasang build CUDA.
Model OpenVINO dijalankan dengan `device='intel:gpu'`; model `.pt` otomatis
memakai CPU. Konversi model ke OpenVINO dapat dilakukan dengan:

```powershell
D:\Workspace\Yolo\yolo-arc\Scripts\yolo export model=D:\Workspace\Yolo\models\yolov8n.pt format=openvino
```

### 3. Inisialisasi Pustaka Mesin Chromium Scraper

(Perlu dijalankan satu kali untuk fitur Scraper)
```powershell
D:\Workspace\Yolo\yolo-arc\Scripts\playwright install chromium
```

### 4. Peluncuran Peladen

```powershell
# Cara utama di Windows
run.bat

# Atau langsung
D:\Workspace\Yolo\yolo-arc\Scripts\python.exe app.py
```
Akses sistem via browser di: `http://localhost:5000`

### 5. Analisis DSP (Offline)

Log CSV ditulis ke `logs/` saat stream berjalan. Setelah data terkumpul:

```powershell
D:\Workspace\Yolo\yolo-arc\Scripts\python.exe analysis\simulate_filters.py
D:\Workspace\Yolo\yolo-arc\Scripts\python.exe analysis\analyze_speed_log.py "logs\log_speed_default_YYYYMMDD_HHMMSS.csv"
D:\Workspace\Yolo\yolo-arc\Scripts\python.exe analysis\traffic_flicker.py "logs\log_traffic_default_YYYYMMDD_HHMMSS.csv"
```

Penjelasan lengkap ada di `analysis/README.md`.


---

## Deployment

### Skalabilitas Hardware (Bottleneck)
- **Latensi Sekuensial Lock:** Pada GPU rumahan tunggal, arsitektur `model_lock` membagi sumber daya (mis. 30 FPS dibagi rata untuk 3 kamera = 10 FPS). 
- Jika disebarkan pada peladen **Multi-GPU**, sangat disarankan untuk melakukan *refactor* dengan melepas ikatan `model_lock` dan meluncurkan sesi YOLO ke perangkat keras berbeda secara terpisah (*e.g., cuda:0, cuda:1*).

### Permissions (Linux Production)
Pastikan folder `train-asset/` memiliki izin baca-tulis (I/O) (`chmod -R 755 train-asset/`) agar fitur *Auto-Screenshot* tidak memicu *File I/O Error*.

---

## Common Issues & Solutions

| Issue | Cause | Solution |
|-------|-------|----------|
| **CUDA Out of Memory (OOM)** | Terlalu banyak kamera/model berat | Gunakan model `yolov8n.pt`, batasi kamera, pastikan `model_lock` tidak dimodifikasi. |
| **Video Lag / Delay Tinggi** | Buffer OpenCV penuh | `frame_queue` ukuran 3 membuang *frame* basi. Pastikan URL stabil atau atur buffer RTSP kamera. |
| **RAM Komputer Penuh** | Playwright Overhead | *Scraper Mode* mengkonsumsi ~200MB RAM/kamera. Nonaktifkan jika bisa memakai RTSP langsung. |
| **ROI Tidak Sesuai Posisi** | Skala CSS Browser kacau | Muat ulang (*refresh*) halaman; sistem akan menghitung ulang *Bounding Rect* Canvas. |

---

## Development Workflow

### Menambah Custom Model Cerdas (Custom Weights)
Sistem memiliki utilitas penelusuran model pintar di `/api/models`. Jika entitas memiliki model buatan khusus (*Custom Trained Model*, misalnya mendeteksi Plat Nomor), cukup **tempatkan file bereksistensi `.pt` atau folder `*_openvino_model` ke `D:\Workspace\Yolo\models`**. Sistem dengan sendirinya memindai file tersebut dan menjadikannya opsi *Dropdown*.

### Memodifikasi UI / Frontend
Silakan ubah `static/style.css` untuk warna/tema. Pastikan tidak menghapus interupsi *pointer-events* pada Canvas UI agar sistem pembuatan Poligon ROI di `app.js` tetap berjalan mulus.
