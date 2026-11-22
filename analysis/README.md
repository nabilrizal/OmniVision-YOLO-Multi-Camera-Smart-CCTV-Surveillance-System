# Analisis DSP Kecepatan & Status Lalu Lintas

Folder ini berisi alat offline untuk mengolah log CSV dari aplikasi OmniVision.
Alat ini tidak mengubah aplikasi berjalan; semua perhitungan dilakukan setelah
data terkumpul.

## Berkas

| Berkas | Fungsi |
|---|---|
| `dsp_common.py` | Fungsi baca CSV, statistik sampling, resampling, desain filter, metrik, dan simpan JSON/CSV. |
| `analyze_speed_log.py` | Menganalisis satu track dari `log_speed_*.csv`: sampling, spektrum, perbandingan filter, pole-zero, dan metrik. |
| `simulate_filters.py` | Membuat sinyal kecepatan sintetis tidak seragam, lalu membandingkan filter terhadap ground truth. |
| `sweep_filters.py` | Menjalankan sapuan parameter MA, EMA, FIR, Butterworth, dan Savitzky-Golay pada satu track. |
| `analyze_image_preprocessing.py` | Menganalisis kernel konvolusi, CLAHE, FFT 2D, PSNR/SSIM, dan dampaknya ke deteksi. |
| `analyze_sampling_aliasing.py` | Menganalisis sampling, downsampling, aliasing, dan dampak laju frame ke deteksi. |
| `run_all.py` | Menjalankan seluruh skrip analisis sintetis sekaligus. |
| `output/` | Hasil analisis (gambar, CSV, JSON). Tidak perlu di-commit. |

## Log yang dipakai

Aplikasi menulis dua jenis log di `logs/` (atau `log_dir` pada konfigurasi stream):

- `log_speed_<stream_id>_<timestamp>.csv`
- `log_traffic_<stream_id>_<timestamp>.csv`

Kolom `log_speed`:

```
t_epoch, cam_id, track_id, cls, cx_px, cy_px, dt_s, d_px,
v_raw_px_s, v_filt_px_s, v_raw_kmh, v_filt_kmh, calibration
```

Kolom `log_traffic`:

```
t_epoch, cam_id, status, raw_status, vehicle_count, avg_speed_kmh,
avg_speed_px_s, speed_unit, candidate_status, candidate_age_s
```

Kolom `v_*_kmh` kosong jika kalibrasi `m_per_px` belum diisi. Saat itu,
analisis memakai `v_raw_px_s` dan hasil kecepatan masih dalam piksel/detik.

## Menjalankan

Gunakan Python dari venv proyek:

```powershell
D:\Workspace\Yolo\yolo-arc\Scripts\python.exe analysis\simulate_filters.py
D:\Workspace\Yolo\yolo-arc\Scripts\python.exe analysis\analyze_speed_log.py "logs\log_speed_default_YYYYMMDD_HHMMSS.csv" --cutoff 1.0
D:\Workspace\Yolo\yolo-arc\Scripts\python.exe analysis\sweep_filters.py "logs\log_speed_default_YYYYMMDD_HHMMSS.csv" --cutoff 1.0
D:\Workspace\Yolo\yolo-arc\Scripts\python.exe analysis\analyze_image_preprocessing.py
D:\Workspace\Yolo\yolo-arc\Scripts\python.exe analysis\analyze_sampling_aliasing.py "logs\log_speed_default_YYYYMMDD_HHMMSS.csv"
D:\Workspace\Yolo\yolo-arc\Scripts\python.exe analysis\run_all.py
```

Opsi penting `analyze_speed_log.py`:

- `--track-id` memilih track tertentu; tanpa opsi ini dipilih track dengan sampel terbanyak.
- `--cam-id` memfilter stream tertentu.
- `--column` memilih `v_raw_kmh` atau `v_raw_px_s`.
- `--fs` menetapkan laju resampling seragam. Tanpa opsi ini dipakai `1 / median(dt)`.
- `--cutoff` frekuensi cutoff low-pass dalam Hz (default 1 Hz).
- `--gt-column` kolom ground truth untuk menghitung RMSE/MAE. Default mengikuti
  kolom kecepatan: `v_gt_kmh` untuk `v_raw_kmh`, `v_gt_px_s` untuk `v_raw_px_s`.

## Alur analisis

1. **Sampling rate dan jitter.** `dt_s` dihitung dari timestamp capture, bukan
   waktu proses. Statistik yang dilaporkan: `fs_eff_hz`, `dt_std_s`,
   `jitter_cv`, `dropout_pct`, `dt_max_s`, dan `dt_min_s`.
2. **Resampling seragam.** Sinyal diinterpolasi linear ke grid waktu seragam.
   Langkah ini wajib sebelum FIR dan Butterworth karena koefisien keduanya
   mengasumsikan sampling seragam. EMA yang sadar `dt` tetap boleh dipakai
   pada data asli.
3. **Spektrum.** PSD Welch dan FFT dipakai untuk melihat komponen frekuensi
   dan memilih cutoff. Garis Nyquist dan cutoff digambar pada plot.
4. **Perbandingan filter.** Lima filter dibandingkan: moving average, EMA,
   FIR Hamming, Butterworth orde 2, dan Savitzky-Golay kausal.
5. **Metrik.** Setiap filter dievaluasi dengan varians, rasio roughness,
   delay, RMSE/MAE (jika ada ground truth), ripple passband, redaman stopband,
   serta status kestabilan dari pole-zero.
6. **Flicker status.** `traffic_flicker.py` menghitung transisi status per 10
   menit untuk status mentah dan status setelah debounce, lalu persentase
   penurunannya.

## Cara membaca hasil

- `var_ratio < 1` berarti filter menekan variasi. Nilai yang terlalu kecil
  dapat berarti sinyal ikut tertahan.
- `roughness_ratio < 1` berarti komponen frekuensi tinggi berkurang.
- `delay_s` adalah pergeseran hasil filter terhadap sinyal mentah. Moving
  average dan FIR simetris memberi delay paling besar.
- `rmse` dan `mae` hanya muncul jika ground truth tersedia. Angka ini yang
  dipakai untuk memilih filter, bukan sekadar `var_ratio`.
- `stable=True` dan `max_pole_magnitude < 1` wajib untuk filter IIR.
- `flicker_reduction` positif berarti debounce mengurangi perubahan status
  yang tidak perlu.

## Catatan metodologis

- EMA yang memakai `dt` adalah sistem waktu-bervariasi. EMA tersebut tidak
  memiliki satu fungsi transfer `H(z)` tetap, sehingga pole-zero dan respons
  frekuensinya hanya pendekatan pada `dt` rata-rata.
- FIR dan Butterworth pada data tidak seragam harus diresampling lebih dulu.
  Tanpa itu, respons filter tidak sesuai desain.
- Savitzky-Golay pada SciPy bersifat non-kausal. Versi di sini digeser menjadi
  kausal agar bisa dipakai online, sehingga ada delay.
- Perhitungan kecepatan memakai `d_px / dt` per frame. Jangan memakai jarak
  kumulatif dibagi waktu total karena cara itu meratakan perubahan kecepatan.
- Outlier kecepatan (lonjakan satu frame) sebaiknya dibuang atau diberi
  ambang `speed_max_dt` sebelum statistik akhir dihitung.

## Batas yang belum bisa diselesaikan dari kode

- Kalibrasi `m_per_px` harus diukur di lapangan. Tanpa itu, satuan kecepatan
  tetap piksel/detik.
- Ground truth kecepatan (GPS atau speed gun) diperlukan untuk RMSE/MAE.
- Hasil untuk paper tetap memerlukan data rekaman nyata, bukan hanya simulasi.
