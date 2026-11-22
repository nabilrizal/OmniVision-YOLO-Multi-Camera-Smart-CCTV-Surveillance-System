# Brief Lengkap Sistem dan Analisis Sismik CCTV x PID

Dokumen ini menjelaskan cara kerja sistem, cara pengambilan data, cara analisis,
hasil yang sudah diperoleh, dan batasan pengujian. Dokumen ditujukan untuk orang
yang akan melanjutkan pekerjaan tanpa mengetahui kode atau sistem sebelumnya.

---

## 1. Sistem Ini Apa

Sistem ini adalah aplikasi web pemantauan CCTV multi-kamera berbasis YOLOv8.
Fungsi utamanya:

1. Mengambil frame dari stream CCTV (MJPEG/RTSP/HTTP) atau file video.
2. Mendeteksi objek memakai model Ultralytics YOLO.
3. Melacak objek antar-frame memakai tracker (ByteTrack atau DeepSORT).
4. Menghitung estimasi kecepatan kendaraan dari perpindahan titik tengah kotak
   deteksi.
5. Menghaluskan sinyal kecepatan secara online per `track_id`.
6. Menulis sinyal kecepatan dan status lalu lintas ke CSV.
7. Menampilkan hasil deteksi ke browser melalui stream MJPEG.

Fokus makalah PID bukan pada YOLO atau webnya, tetapi pada sinyal kecepatan
`x[n]`: sampling, spektrum, filter FIR/IIR, kestabilan, dan delay.

---

## 2. Lingkungan yang Dipakai

- OS: Zorin OS 18.1 (Ubuntu noble)
- GPU: NVIDIA RTX 3050 8 GB
- Driver: 580.178.04, CUDA driver 13.0
- Python: 3.12
- Virtual environment: `yolo-arc/` di root proyek
- PyTorch: 2.11.0+cu128
- Ultralytics: 8.4.x
- Model default pengujian: `models/yolov8m.pt`
- Device inferensi: `"0"` (GPU CUDA)
- Flask berjalan di port `5000`

Jika PyTorch CUDA tidak tersedia, kode otomatis memakai CPU. OpenVINO tetap
tersedia sebagai fallback, tetapi pengujian ini memakai `.pt` di GPU.

---

## 3. Cara Menjalankan Sistem

Dari root proyek:

```bash
./run.sh
```

Atau langsung:

```bash
./yolo-arc/bin/python app.py
```

Buka:

```text
http://127.0.0.1:5000
```

Jika port 5000 sudah dipakai proses lama:

```bash
fuser -k 5000/tcp
./run.sh
```

Stream default bernama `default` dengan nama tampilan `Simpang Bale Padi`.
Stream ini otomatis dibuat saat aplikasi start, tetapi tidak otomatis berjalan.
Untuk memulai dari API:

```bash
curl -X POST http://127.0.0.1:5000/api/start_stream/default \
  -H 'Content-Type: application/json' -d '{"source_type":"url"}'
```

Untuk berhenti:

```bash
curl -X POST http://127.0.0.1:5000/api/stop_stream/default
```

Log akan di-flush dan file ditutup saat stream dihentikan.

---

## 4. Arsitektur Proses

Alur data:

```text
Browser / UI
   |
   v
Flask API + halaman web
   |
   v
StreamContext (satu objek per kamera)
   |
   +--> capture thread
   |      - membuka stream CCTV dengan OpenCV
   |      - membaca frame
   |      - menyimpan (frame, timestamp) ke frame_queue (maxsize 3)
   |      - jika queue penuh, frame lama/baru dibuang agar latensi rendah
   |
   +--> inference thread
          - mengambil frame dari frame_queue
          - menjalankan YOLO track/predict
          - menghitung kecepatan dari centroid
          - menghaluskan dengan filter online per track_id
          - menulis CSV speed
          - menghitung status lalu lintas (opsional)
          - menulis CSV traffic (jika aktif)
          - mengirim frame JPEG ke broadcast_queue (maxsize 10)
   |
   v
Browser menerima MJPEG lewat /video_feed/<stream_id>
```

Catatan penting:

- Capture dan inferensi berjalan di thread terpisah.
- `frame_queue` kecil (3) supaya sistem tidak menumpuk frame lama.
- Penulisan CSV dilakukan di luar `model_lock`, sehingga tidak memperlambat
  inferensi.
- Jika CUDA tersedia, inferensi memakai FP16 (`half=True`) untuk performa.
- Auto-enhance dinonaktifkan secara default karena menambah beban dan pada
  pengujian sempat menurunkan jumlah deteksi.

---

## 5. Stream Default dan ROI

### 5.1 Stream default

Saat aplikasi start, fungsi `init_default_stream()` membuat stream `default`
dengan:

- Nama: `Simpang Bale Padi`
- URL CCTV: ZoneMinder Sukoharjo, monitor 80
- Model: `yolov8m.pt`
- ROI: dibaca dari `roi_multi.json`
- Kalibrasi: default Bale Padi jika tidak ada nilai manual

### 5.2 ROI yang tersimpan

File: `roi_multi.json`

Struktur:

```json
{
  "default": [
    [[x1, y1], [x2, y2], "..."]
  ]
}
```

Koordinat ROI disimpan dalam bentuk normalisasi `0..1` terhadap lebar dan
tinggi frame. Jumlah titik pada ROI `default` saat ini: 16 titik.

ROI dimuat ke `ctx.config['roi_normalized']`. ROI hanya dipakai jika
`use_roi` diaktifkan.

Catatan teknis penting:

- Pada kode saat ini, jika sebuah objek punya titik tengah DI DALAM poligon
  ROI, objek tersebut dilewati.
- README menyebut ROI sebagai "inclusion" (hanya memproses area dalam poligon),
  tetapi implementasi kode saat ini adalah sebaliknya.
- Jika ROI dimaksudkan untuk membatasi deteksi ke area jalan, kondisi ini perlu
  diperiksa dan kemungkinan dibalik.

---

## 6. Cara Kecepatan Dihitung

Untuk setiap kendaraan yang dilacak:

1. Ambil titik tengah kotak: `cx = (x1 + x2) / 2`, `cy = (y1 + y2) / 2`.
2. Simpan posisi dan timestamp frame sebelumnya untuk `track_id` yang sama.
3. Hitung:

```text
dt    = t[n] - t[n-1]
dx_px = cx[n] - cx[n-1]
dy_px = cy[n] - cy[n-1]
d_px  = sqrt(dx_px^2 + dy_px^2)
```

4. Konversi ke meter memakai kalibrasi:

```text
m_per_px_x = 20.35 / frame_width
m_per_px_y = 43.93 / frame_height
```

Label kalibrasi: `bale_padi_default`.

5. Hitung kecepatan:

```text
d_m      = sqrt((dx_px * m_per_px_x)^2 + (dy_px * m_per_px_y)^2)
v_raw    = (d_m / dt) * 3.6        # km/jam
```

Jika `m_per_px_x` dan `m_per_px_y` diisi manual, label menjadi `config_xy`.
Jika `m_per_px` diisi, label menjadi `config`.

6. Kecepatan mentah `v_raw` diumpankan ke filter online per `track_id`.
7. Hasil filter `v_filt` dan nilai mentah ditulis ke CSV.

Aturan validasi:

- `dt <= 1 ms` diabaikan dan state di-reset.
- `dt > speed_max_dt` (default 2 detik) diabaikan dan filter di-reset.
- Filter hanya bermakna jika tracker menghasilkan `track_id >= 0`.
- Jika tracker mati dan `track_id = -1`, kecepatan tidak dihitung.

Kelas COCO yang dihitung sebagai kendaraan: `2` car, `3` motorcycle, `5` bus,
`7` truck.

---

## 7. Filter Online

File: `dsp_filters.py`

Dua filter utama:

### 7.1 EMA sadar-dt

```text
a_n = exp(-dt_n / tau)
y[n] = a_n * y[n-1] + (1 - a_n) * x[n]
```

Default: `tau = 0.5 s`.

Kelebihan: tidak mengasumsikan sampling seragam, cocok saat frame drop.

### 7.2 Moving average berbasis waktu

Menyimpan sampel dalam jendela waktu `window_s` (default 2 detik), lalu
menghitung rata-rata sampel yang masih berada di jendela.

### 7.3 Pilihan filter

Filter online yang tersedia:

- `ema`: EMA sadar-dt
- `ma`: moving average berbasis waktu
- `fir`: FIR Hamming kausal
- `butterworth`: Butterworth IIR orde 2 kausal
- `median`: median filter
- `hampel`: Hampel outlier filter
- `hampel_ema`: Hampel lalu EMA
- `hampel_ma`: Hampel lalu moving average
- `none`: tanpa filter

Konfigurasi stream:

- `speed_filter`: pilihan filter di atas
- `speed_filter_tau`: konstanta waktu EMA
- `speed_filter_window_s`: lebar jendela MA
- `speed_filter_cutoff`: cutoff FIR/Butterworth (Hz)
- `speed_filter_fs`: fs desain FIR/Butterworth (Hz)
- `speed_filter_order`: orde Butterworth
- `speed_filter_hampel_window`: ukuran jendela Hampel
- `speed_filter_hampel_sigma`: ambang sigma Hampel
- `speed_max_dt`: batas `dt` valid

Catatan: FIR dan Butterworth online memakai fs desain nominal (`speed_filter_fs`),
bukan fs per sampel. Untuk data dengan jitter besar, EMA/MA/Hampel lebih tepat
karena memakai `dt` aktual.

Reset filter dilakukan saat:

- `dt` tidak valid,
- pergantian jam (statistik dan state track dibersihkan),
- track lama tidak muncul lagi (cleanup setelah 5 detik).

---

## 8. Data yang Dicatat

Direktori default: `logs/`

File dibuat baru setiap stream start:

```text
log_speed_<cam_id>_<YYYYmmdd_HHMMSS>.csv
log_traffic_<cam_id>_<YYYYmmdd_HHMMSS>.csv
```

Logger menulis header saat file dibuat, melakukan flush setiap 50 baris, dan
menutup file saat stream di-stop. Timestamp ada di kolom `t_epoch` dan di nama
file.

### 8.1 Kolom log speed

| Kolom | Arti |
|---|---|
| `t_epoch` | Waktu riil frame diproses (detik) |
| `cam_id` | ID stream/kamera |
| `track_id` | ID lacak objek |
| `cls` | Nama kelas objek |
| `cx_px`, `cy_px` | Titik tengah kotak (piksel) |
| `dt_s` | Selisih waktu dari frame sebelumnya track yang sama |
| `d_px` | Perpindahan centroid (piksel) |
| `v_raw_px_s` | Kecepatan mentah dalam piksel/detik |
| `v_filt_px_s` | Kecepatan terfilter dalam piksel/detik |
| `v_raw_kmh` | Kecepatan mentah km/jam |
| `v_filt_kmh` | Kecepatan terfilter km/jam |
| `calibration` | Label kalibrasi yang dipakai |

### 8.2 Kolom log traffic

| Kolom | Arti |
|---|---|
| `t_epoch` | Waktu riil |
| `cam_id` | ID stream |
| `status` | Status setelah debounce |
| `raw_status` | Status mentah sebelum debounce |
| `vehicle_count` | Jumlah kendaraan saat itu |
| `avg_speed_kmh` | Rata-rata kecepatan terfilter km/jam |
| `avg_speed_px_s` | Rata-rata kecepatan piksel/detik |
| `speed_unit` | Satuan yang dipakai |
| `candidate_status` | Kandidat status yang sedang ditunggu |
| `candidate_age_s` | Lama kandidat bertahan |

Catatan: status lalu lintas hanya dihitung jika `detect_traffic_jam = true`.
Pada pengujian ini fitur tersebut tidak diaktifkan, sehingga
`log_traffic_*.csv` hanya berisi header.

---

## 9. Data Pengujian 24 Jam

- File speed: `logs/log_speed_default_20261104_030318.csv`
- Ukuran: sekitar 223 MB
- Jumlah baris: sekitar 2.170.000 baris
- Log traffic: `logs/log_traffic_default_20261104_030318.csv` (hanya header)
- Track yang dianalisis: `207365`
- Jumlah sampel track tersebut: 45.674
- Durasi track: 1.920,5 detik (sekitar 32 menit)

File besar karena berisi banyak `track_id` dalam satu sesi panjang. Analisis
memilih satu track terpanjang agar sinyal cukup panjang untuk analisis spektrum
dan filter. Track lain tetap tersedia di CSV jika ingin dianalisis terpisah.

---

## 10. Cara Analisis Dijalankan

Semua skrip ada di `analysis/` dan dijalankan dengan Python venv:

```bash
./yolo-arc/bin/python analysis/analyze_speed_log.py \
  "logs/log_speed_default_20261104_030318.csv" --cutoff 1.0

./yolo-arc/bin/python analysis/sweep_filters.py \
  "logs/log_speed_default_20261104_030318.csv" --track-id 207365 --cutoff 1.0

./yolo-arc/bin/python analysis/analyze_sampling_aliasing.py \
  "logs/log_speed_default_20261104_030318.csv" --track-id 207365

./yolo-arc/bin/python analysis/analyze_image_preprocessing.py \
  --image /path/ke/frame.jpg
```

Untuk simulasi sintetis lengkap:

```bash
./yolo-arc/bin/python analysis/run_all.py
```

Semua output masuk ke `analysis/output/`.

---

## 11. Cara Kerja Setiap Analisis

### 11.1 `analyze_speed_log.py`

Tujuan: menganalisis satu track dan membandingkan filter.

Langkah:

1. Baca CSV speed.
2. Pilih `track_id` tertentu, atau otomatis pilih track dengan baris terbanyak.
3. Urutkan berdasarkan `t_epoch`.
4. Pilih kolom kecepatan (`v_raw_kmh` diutamakan, lalu `v_raw_px_s`).
5. Hitung statistik sampling dari `dt`.
6. Resample ke grid waktu seragam memakai interpolasi linear.
7. Bangun filter: MA M=5, EMA a=0.8, FIR Hamming N=21, Butterworth orde 2,
   Savitzky-Golay kausal N=11.
8. Jalankan filter kausal `lfilter`.
9. Hitung metrik: variance ratio, roughness ratio, delay, ripple passband,
   stopband attenuation, stabilitas pole.
10. Hitung spektrum Welch dan FFT.
11. Simpan JSON, CSV, dan plot.

### 11.2 `sweep_filters.py`

Sama seperti di atas, tetapi menyapu parameter:

- MA: M = 3, 5, 9
- EMA: tau = 0.3, 0.5, 1.0 s
- FIR Hamming: N = 11, 21, 41
- Butterworth: fc = 0.5, 1.0, 2.0 Hz
- Savitzky-Golay: N = 11

Tujuannya melihat trade-off antara penghalusan dan delay.

### 11.3 `analyze_sampling_aliasing.py`

Tujuan: melihat kualitas sampling dan risiko aliasing.

- Menghitung fs efektif, jitter, dropout.
- Melakukan downsampling x2, x3, x5.
- Menghitung rasio energi spektrum di atas Nyquist baru.
- Membuat ilustrasi aliasing sintetis (1 Hz + 12 Hz, sampling 10 Hz).
- Opsional menghitung dampak pengurangan frame terhadap jumlah deteksi video.

### 11.4 `traffic_flicker.py`

Tujuan: mengukur jumlah perubahan status lalu lintas per 10 menit sebelum dan
sesudah debounce. Skrip ini membutuhkan `log_traffic` yang berisi data.
Pada pengujian ini tidak dijalankan karena deteksi macet diskip.

### 11.5 `analyze_image_preprocessing.py`

Tujuan: menganalisis preprocessing citra.

- Membuat kernel: identity, box blur, Gaussian, sharpen, Sobel X/Y, Laplacian.
- CLAHE dengan clip limit 1, 2, 4.
- Menghitung PSNR dan SSIM terhadap citra asli.
- Menampilkan FFT 2D.
- Opsional mengukur jumlah deteksi dan confidence sebelum/sesudah preprocessing.

Pada pengujian ini, frame CCTV yang dipakai tidak menghasilkan deteksi kuat,
sehingga tabel dampak deteksi berisi nol. Bagian ini dibatasi pada analisis
kernel, PSNR/SSIM, dan spektrum.

---

## 12. Metrik yang Dipakai

| Metrik | Arti |
|---|---|
| `fs_eff_hz` | Laju sampling efektif dari timestamp riil |
| `jitter_cv` | Koefisien variasi `dt`; makin besar makin tidak seragam |
| `dropout_pct` | Persentase `dt > 1.5 x median(dt)` |
| `var_ratio` | varian sinyal terfilter / varian mentah; kecil = lebih halus |
| `roughness_ratio` | std selisih terfilter / std selisih mentah |
| `delay_s` | Delay dari korelasi silang sinyal mentah dan terfilter |
| `rmse`, `mae` | Galat terhadap ground truth; kosong jika tidak ada ground truth |
| `passband_ripple_db` | Riak di passband |
| `stopband_atten_db` | Redaman di stopband |
| `max_pole_magnitude` | Besar pole maksimum; < 1 berarti stabil |
| `energy_above_new_nyquist_ratio` | Energi yang berpotensi alias setelah downsampling |

---

## 13. Hasil Analisis yang Sudah Diperoleh

Sumber: track `207365`, kolom `v_raw_kmh`.

### 13.1 Sampling

| Parameter | Nilai |
|---|---|
| Jumlah sampel | 45.674 |
| Durasi | 1.920,5 s |
| fs efektif | 23,78 Hz |
| dt mean | 0,0420 s |
| dt std | 0,0302 s |
| dt median | 0,0424 s |
| Jitter CV | 0,718 |
| Dropout | 8,39% |
| dt maksimum | 1,0898 s |
| dt minimum | 0,0010 s |

Interpretasi:

- Sampling tidak seragam; jitter cukup besar.
- Ada frame yang drop, terlihat dari dropout 8,39% dan dt maksimum sekitar
  1,09 detik.
- Karena itu filter sadar-dt dan resampling ke grid seragam penting.

### 13.2 Filter utama

| Filter | Stabil | var_ratio | roughness_ratio | Delay |
|---|---|---|---|---|
| FIR Hamming N=21 | Ya | 0,181 | 0,052 | 0,424 s |
| Butterworth orde 2 fc=1 Hz | Ya | 0,201 | 0,064 | 0,212 s |
| EMA a=0.8 (tau 0,5 s) | Ya | 0,207 | 0,157 | 0 s |
| MA M=5 | Ya | 0,315 | 0,212 | 0,085 s |
| Savitzky-Golay N=11 | Ya | 0,329 | 0,187 | 0,212 s |

Interpretasi:

- FIR Hamming paling menghaluskan (var_ratio terkecil), tetapi delay paling
  besar.
- EMA memberi penghalusan hampir sama dengan Butterworth, tetapi delay yang
  terukur nol pada korelasi silang.
- Butterworth berada di tengah: penghalusan baik, delay setengah FIR.
- Semua filter stabil (pole di dalam lingkaran satuan).
- RMSE/MAE kosong karena tidak ada ground truth.

### 13.3 Sweep parameter

Contoh hasil penting:

- EMA tau=1.0 s: var_ratio 0,069, delay 0,169 s.
- EMA tau=0.5 s: var_ratio 0,109, delay 0,042 s.
- EMA tau=0.3 s: var_ratio 0,153, delay 0 s.
- FIR Hamming N=41: var_ratio 0,161, delay 0,847 s.
- Butterworth fc=0.5 Hz: var_ratio 0,129, delay 0,381 s.
- Butterworth fc=1.0 Hz: var_ratio 0,201, delay 0,212 s.
- Butterworth fc=2.0 Hz: var_ratio 0,304, delay 0,085 s.

Trade-off utama: semakin halus, semakin besar delay.

### 13.4 Aliasing / downsampling

| Downsample | fs baru | Energi di atas Nyquist baru |
|---|---|---|
| x2 | 11,89 Hz | 39,8% |
| x3 | 7,93 Hz | 56,1% |
| x5 | 4,76 Hz | 69,2% |

Interpretasi:

- Semakin rendah laju sampling, semakin banyak energi di atas Nyquist yang
  berpotensi muncul sebagai alias.
- Hasil ini mendukung pembahasan batas Nyquist dan pentingnya laju frame yang
  memadai.

### 13.5 Preprocessing

Output yang ada:

- `image_preprocessing_metrics.csv`: PSNR/SSIM untuk kernel dan CLAHE.
- `image_kernels.png`: perbandingan kernel.
- `image_fft2.png`: FFT 2D citra asli vs CLAHE vs CLAHE+sharpen.
- `clahe_clip*.png`: hasil CLAHE.
- `image_detection_impact.csv`: dampak ke deteksi (semua nol pada frame uji).

Keterbatasan: frame yang dianalisis tidak memiliki kendaraan dengan confidence
tinggi, sehingga dampak preprocessing ke deteksi belum bisa disimpulkan.

---

## 14. Hasil yang Diharapkan untuk Makalah

Bagian yang bisa langsung dipakai:

1. Tabel statistik sampling: fs efektif, jitter, dropout.
2. Plot histogram `dt`.
3. Plot spektrum Welch/FFT dengan garis Nyquist.
4. Tabel H(z), pole-zero, dan respons frekuensi semua filter.
5. Tabel metrik filter: var_ratio, roughness, delay, ripple, stopband.
6. Plot kecepatan mentah vs terfilter.
7. Tabel dan plot aliasing/downsampling.
8. Tabel PSNR/SSIM dan FFT 2D untuk preprocessing.

Hipotesis yang bisa dibahas:

- H1: noise getaran kotak deteksi dapat diredam filter low-pass. Bukti:
  var_ratio dan roughness turun pada semua filter.
- H2: IIR memberi delay lebih kecil per tingkat penghalusan dibanding FIR.
  Bukti: EMA/Butterworth punya delay lebih kecil daripada FIR Hamming pada
  penghalusan setara.
- H3: filter menurunkan flicker status macet. Tidak diuji karena deteksi macet
  diskip.

---

## 15. Batasan Pengujian

1. Tidak ada ground truth kecepatan, sehingga RMSE/MAE tidak bisa dihitung.
2. Deteksi kemacetan dan flicker status tidak diuji.
3. Hanya satu kamera/sudut (Simpang Bale Padi).
4. Kalibrasi memakai nilai hardcode Bale Padi, bukan pengukuran lapangan baru.
5. Dampak preprocessing ke deteksi belum terukur karena frame uji lemah.
6. Analisis filter hanya memakai satu track terpanjang; hasil track lain bisa
   berbeda.
7. Ada kemungkinan ID switch pada tracker; filter di-reset saat track baru.
8. Implementasi ROI saat ini perlu dicek karena berbeda dari istilah inclusion
   di README.

---

## 16. Daftar File Output

File utama di `analysis/output/`:

| File | Isi |
|---|---|
| `brief_analisis.md` | Dokumen ini |
| `sampling_track_207365.json` | Statistik sampling |
| `sampling_hist_track_207365.png` | Histogram dt |
| `spectrum_track_207365.csv` | Spektrum Welch |
| `spectrum_track_207365.png` | Plot spektrum |
| `spectrum_fft_track_207365.csv` | Spektrum FFT |
| `filter_metrics_track_207365.csv` | Metrik filter utama |
| `filter_sweep_track_207365_sweep.csv` | Hasil sweep parameter |
| `filter_details_track_207365.json` | Koefisien b/a, pole, zero |
| `filter_design_track_207365.png` | Pole-zero dan respons frekuensi |
| `speed_filters_track_207365.png` | Plot mentah vs terfilter |
| `sampling_aliasing_summary.json` | Statistik sampling, downsampling, aliasing |
| `aliasing_synthetic.png` | Ilustrasi aliasing sintetis |
| `image_preprocessing_metrics.csv` | PSNR/SSIM |
| `image_detection_impact.csv` | Dampak preprocessing ke deteksi |
| `image_kernels.png` | Perbandingan kernel |
| `image_fft2.png` | FFT 2D |
| `clahe_clip*.png` | Hasil CLAHE |
| `kernel_*.png` | Hasil kernel |

File `synthetic_*` berasal dari simulasi `run_all.py`, bukan data uji 24 jam.

---

## 17. Catatan untuk Pengembang Berikutnya

1. Untuk mengaktifkan deteksi macet: set `detect_traffic_jam = true` pada
   konfigurasi stream, lalu log traffic akan terisi.
2. Untuk mengukur RMSE/MAE: tambahkan kolom ground truth (`v_gt_kmh`) ke CSV
   atau sediakan file ground truth terpisah.
3. Untuk mengukur dampak preprocessing: jalankan
   `analyze_image_preprocessing.py --image <frame dengan kendaraan>`.
4. Untuk ROI: verifikasi apakah yang diinginkan inclusion atau exclusion;
   kode saat ini melewati objek di dalam poligon.
5. Untuk pengujian lebih dari 24 jam: pastikan disk cukup; log bisa ratusan MB
   per sesi.
6. Untuk hasil yang lebih adil, analisis beberapa track, bukan hanya track
   terpanjang.
