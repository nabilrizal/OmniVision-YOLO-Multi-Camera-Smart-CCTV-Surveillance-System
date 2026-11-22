# Brief Pengembangan: Sismik CCTV x Tugas Projek Pengolahan Isyarat Digital (PID)

Dokumen ini adalah rujukan kerja untuk melinearkan project **Sismik CCTV** (YOLOv8 Multi-Camera Intelligent Monitor) dengan **RPS PID (kode 08073120347)** dan **Tugas Projek** (makalah berbasis kajian paper + simulasi, kelompok 3 mahasiswa).

> Catatan dasar: bagian "kondisi sekarang" disusun dari `README.md`. File `app.py` belum diperiksa, jadi titik integrasi kode (Bagian 7) perlu dicocokkan dulu dengan kode asli.

---

## 1. Ringkasan

**Judul kerja makalah (usulan):**
"Perbandingan Filter Digital FIR dan IIR untuk Penghalusan Estimasi Kecepatan Kendaraan pada Sistem Monitoring CCTV Berbasis YOLOv8"

**Inti ide (satu paragraf):**
Kecepatan kendaraan di Sismik dihitung dari perpindahan titik tengah kotak deteksi antar frame. Kotak YOLO bergetar beberapa piksel, dan interval antar frame tidak konstan karena `frame_queue` membuang frame lama. Akibatnya sinyal kecepatan mentah x[n] noisy dan status macet bisa berkedip. Kecepatan diperlakukan sebagai sinyal waktu diskrit, dianalisis (sampling, spektrum, Transformasi Z), lalu dihaluskan dengan filter FIR dan IIR yang dibandingkan secara kuantitatif.

**Kenapa nyambung ke tugas dan RPS:**
- Tugas: topik "pengolahan isyarat / pengolahan citra / penapisan isyarat", ada makalah + simulasi.
- RPS: CPMK-1 sampai CPMK-5 (sampling, Transformasi Z, DFT/FFT, filter FIR, filter IIR) dan metode Team Based Project pada pertemuan 13-16 (bobot 25%).

**Yang BUKAN fokus makalah:** YOLOv8, DeepSORT, Playwright, Flask, multithreading. Ini hanya platform dan sumber data, bukan kontribusi.

---

## 2. Ketentuan Tugas dan RPS

### 2.1 Tugas Projek (dari slide)
- Menyusun makalah berdasarkan kajian paper dan membuat simulasi.
- Topik: pengolahan isyarat, pengolahan citra, isyarat dan sistem, penapisan isyarat.
- Tugas kolaborasi, 1 kelompok = 3 mahasiswa.

| Komponen penilaian tugas | Bobot |
|---|---|
| Presentasi kelompok | 20% |
| Progress report individu | 20% |
| Presentasi akhir individu | 20% |
| Makalah akhir individu | 30% |
| Bukti submission (jurnal / HKI / seminar / konferensi) | 10% |

### 2.2 RPS PID (ringkas)
| Pertemuan | CPMK | Materi inti |
|---|---|---|
| 1-2 | CPMK-1 | Sinyal dan sistem waktu diskrit, sampling |
| 3-5 | CPMK-2 | Analisis Fourier, DTFT, sampling |
| 6-8 | CPMK-3 | Transformasi Z, invers Z, analisis transformasi sistem |
| 9-12 | CPMK-4 | DFS, DFT, FFT radix-2, FFT untuk N komposit |
| 13-16 | CPMK-5 | Struktur sistem FIR/IIR, desain filter FIR dan IIR (Team Based Project) |

Rujukan RPS: Proakis & Manolakis (2014), Hayes (1999, Schaum's), Oppenheim & Schafer (2014).

---

## 3. Kondisi Sekarang vs Target

### 3.1 Kondisi sekarang (dari README)
- Estimasi kecepatan: rasio jarak dunia nyata ke piksel (km/h), saat ini disebut untuk "Simpang Bale Padi".
- Deteksi kemacetan (early access): kepadatan jumlah kendaraan + rata-rata kecepatan semua objek terlacak.
- Global Auto Enhance: CLAHE dan penajaman otomatis.
- `frame_queue` maxsize 3, frame lama dibuang demi latensi rendah.
- Statistik direset tiap pergantian jam (`datetime.now().hour`).
- Tidak ada: logging sinyal kecepatan, analisis spektrum, analisis sampling, desain atau perbandingan filter, evaluasi terhadap ground truth.

### 3.2 Perbandingan

| Aspek | Sekarang | Target pengembangan | Materi RPS |
|---|---|---|---|
| Sinyal kecepatan | Dipakai langsung | Dicatat ke CSV sebagai x[n] per track_id | Sinyal waktu diskrit (1-2) |
| Laju sampling | Dianggap FPS kamera | Diukur dari timestamp riil (FPS efektif, jitter dt, persen frame hilang) | Sampling (3-5) |
| Noise | Tidak dianalisis | Dianalisis spektrum (Welch/FFT), sumber noise diidentifikasi | DTFT, DFT/FFT (3-5, 9-12) |
| Penghalusan | Tidak ada atau rata-rata biasa | 4-5 filter dibandingkan (MA, EMA, FIR window, Butterworth, opsional Savitzky-Golay) | FIR dan IIR (13-16) |
| Model sistem | Tidak ada | Tiap filter dimodelkan H(z): pole-zero, kestabilan, respons frekuensi | Transformasi Z (6-8) |
| Bukti keberhasilan | Subjektif | RMSE vs ground truth, variansi, delay, flicker status macet | Hasil makalah |
| Status macet | Rawan berkedip | Stabil, diukur sebelum vs sesudah | Hasil makalah |
| Citra (anggota 2) | CLAHE + sharpening tanpa analisis | Analisis kernel konvolusi dan spektrum 2D, PSNR/SSIM | Konvolusi, DFT |

---

## 4. Arsitektur Pipeline Target

```
Frame CCTV -> YOLOv8 + tracker -> titik tengah (cx, cy) + timestamp riil t[n]
   -> selisih posisi d[n] (piksel) -> x[n] = d[n] * m_per_px / dt[n]  (kecepatan mentah, km/h)
        |-> [LOGGER CSV]  (untuk analisis offline dan makalah)
        v
   [FILTER per track_id]  y[n] = f(x[n], x[n-1], ..., y[n-1], ...)
        v
   rata-rata kecepatan semua kendaraan -> status macet (+ kepadatan)
```

Prinsip: `dt[n] = t[n] - t[n-1]` memakai waktu riil, bukan 1/FPS tetap, supaya frame yang di-drop tidak membuat kecepatan salah hitung.

---

## 5. Rencana Pengembangan per Tahap

### Tahap 0: Persiapan dan baseline
- Pilih 1-2 kamera dengan sudut tetap dan jarak referensi yang bisa diukur di lapangan.
- Rekam atau ambil 15-30 menit video untuk tiap kondisi (lancar dan padat).
- Catat `m_per_px` dan cara kalibrasinya.
- **Selesai jika:** ada video uji + nilai m_per_px terdokumentasi.

### Tahap 1: Logging sinyal (RPS 1-2, progress report 1)
- Tambah logger CSV di backend (skema di Bagian 7.2).
- Simpan kecepatan mentah, kecepatan terfilter (sementara sama), timestamp riil.
- **Selesai jika:** CSV terisi untuk >= 100 kendaraan, tidak ada crash saat jalan 30 menit.

### Tahap 2: Analisis sampling dan spektrum (RPS 3-5)
- Hitung FPS efektif: `1 / mean(dt)`, jitter `std(dt)`, persen `dt > 1.5 x median(dt)`.
- Resample x[n] ke grid waktu seragam, hitung spektrum (Welch) dan FFT.
- Periksa batas Nyquist: fs/2. Contoh fs = 10 FPS, maka 5 Hz.
- **Selesai jika:** ada plot spektrum + tabel statistik sampling.

### Tahap 3: Pemodelan filter di domain Z (RPS 6-8)
- Turunkan H(z) tiap filter (Bagian 6).
- Plot pole-zero dan respons frekuensi (`scipy.signal.freqz`).
- **Selesai jika:** semua filter punya H(z), diagram pole-zero, dan status kestabilan.

### Tahap 4: Desain dan simulasi offline (RPS 9-16)
- Jalankan filter pada data CSV Tahap 1 (skrip di Bagian 7.3).
- Sapu parameter (Bagian 8) dan hitung metrik.
- **Selesai jika:** tabel perbandingan metrik + plot sebelum/sesudah.

### Tahap 5: Integrasi ke Sismik
- Pasang filter terpilih ke backend (Bagian 7.1), per track_id.
- Bandingkan perilaku status macet sebelum dan sesudah pada video yang sama.
- **Selesai jika:** status macet berjalan dengan filter, flicker turun terukur.

### Tahap 6: Penulisan dan submission
- Susun makalah (Bagian 10), siapkan presentasi akhir.
- Siapkan bukti submission (Bagian 11).

---

## 6. Spesifikasi Filter

Notasi: x = masukan (kecepatan mentah), y = keluaran, T = periode sampling, fs = 1/T.

| Filter | Persamaan beda | Jenis | H(z) | Catatan |
|---|---|---|---|---|
| Moving average (M sampel) | y[n] = (1/M) * jumlah x[n-k], k = 0..M-1 | FIR | (1/M) * (1 - z^-M) / (1 - z^-1) | Selalu stabil. Delay = (M-1)/2 sampel. Zero di akar ke-M dari 1, kecuali z = 1 |
| Eksponensial (EMA) | y[n] = a*y[n-1] + (1-a)*x[n] | IIR orde 1 | (1-a) / (1 - a*z^-1) | Pole di z = a, stabil jika abs(a) < 1. Gain DC = 1. Respons impuls h[n] = (1-a) * a^n |
| FIR window (Hamming) | y[n] = jumlah h[k]*x[n-k], k = 0..N-1 | FIR | jumlah h[k]*z^-k | Fase linear, delay = (N-1)/2 sampel. Contoh N = 21 (orde 20) berarti delay 10 sampel |
| Butterworth low-pass orde 2 | koefisien dari `scipy.signal.butter` | IIR | B(z)/A(z) | Cek semua pole di dalam lingkaran satuan |
| Savitzky-Golay (opsional) | fit polinomial kuadrat terkecil pada jendela geser | FIR | koefisien tetap | Menjaga bentuk puncak lebih baik dari MA. Cocok untuk turunan (percepatan) |

**Konstanta waktu EMA:** tau = -T / ln(a). Contoh a = 0.8 dan T = 0.1 detik (10 FPS) memberi tau sekitar 0.45 detik.

**Penanganan sampling tak seragam (untuk implementasi online):**
`a_n = exp(-dt_n / tau)` lalu `y[n] = a_n*y[n-1] + (1 - a_n)*x[n]`. Dengan ini filter tetap konsisten walau frame di-drop. Untuk analisis spektrum dan desain FIR/Butterworth, data di-resample ke grid seragam lebih dulu (Bagian 7.3).

**Trade-off yang harus dibahas di makalah:** makin halus berarti makin besar delay. Deteksi macet butuh respons cukup cepat, jadi pilih titik kompromi berdasarkan metrik, bukan perasaan.

---

## 7. Spesifikasi Teknis dan Kode

### 7.1 Titik integrasi di `app.py` (perlu dicocokkan dengan kode asli)
1. Di `inference_worker`, cari fungsi atau blok yang menghitung kecepatan (`speed`, `km/h`, `ratio`).
2. Ganti interval waktu tetap dengan `dt` dari timestamp riil per track.
3. Simpan satu objek filter per `track_id` di dictionary per kamera (di dalam `StreamContext` atau struktur setara).
4. **Penting:** bersihkan dictionary filter di tempat yang sama dengan reset tiap jam (`clear()` pada `tracked_ids`), supaya tidak terjadi memory leak.
5. Jika `tracker = off` (ID dipalsukan -1), filter per-ID tidak bermakna. Fitur ini hanya aktif saat tracker menyala.
6. Pastikan penulisan CSV tidak berada di dalam `with model_lock:` supaya tidak memperlambat inferensi.

### 7.2 Skema CSV logger
File baru per sesi (jangan menimpa log lama), contoh nama: `log_speed_<cam>_<YYYYmmdd_HHMMSS>.csv`.

| Kolom | Isi |
|---|---|
| t_epoch | Waktu riil frame diproses (detik, float) |
| cam_id | ID kamera |
| track_id | ID lacak |
| cls | Kelas objek |
| cx_px, cy_px | Titik tengah kotak (piksel) |
| dt_s | Selisih waktu dari frame sebelumnya milik track yang sama |
| d_px | Perpindahan (piksel) |
| v_raw_kmh | Kecepatan mentah |
| v_filt_kmh | Kecepatan terfilter (diisi setelah Tahap 5) |

```python
import csv, os, time

class SpeedLogger:
    def __init__(self, cam_id):
        stamp = time.strftime("%Y%m%d_%H%M%S")
        self.path = f"log_speed_{cam_id}_{stamp}.csv"
        self.f = open(self.path, "w", newline="")
        self.w = csv.writer(self.f)
        self.w.writerow(["t_epoch", "cam_id", "track_id", "cls", "cx_px", "cy_px",
                         "dt_s", "d_px", "v_raw_kmh", "v_filt_kmh"])
        self._n = 0

    def log(self, *row):
        self.w.writerow(row)
        self._n += 1
        if self._n % 50 == 0:
            self.f.flush()

    def close(self):
        self.f.close()
```

### 7.3 Filter online (EMA sadar-dt)
```python
import math

class SpeedFilter:
    """y[n] = a_n*y[n-1] + (1-a_n)*x[n], a_n = exp(-dt/tau)"""
    def __init__(self, tau=0.5):
        self.tau = tau
        self.y = None
        self.t_prev = None

    def update(self, x, t):
        if self.y is None or self.t_prev is None:
            self.y = x
        else:
            dt = max(t - self.t_prev, 1e-3)
            a = math.exp(-dt / self.tau)
            self.y = a * self.y + (1 - a) * x
        self.t_prev = t
        return self.y
```

### 7.4 Simulasi offline (Python atau Colab)
```python
import numpy as np, pandas as pd
from scipy import signal

df = pd.read_csv("log_speed_cam1_YYYYmmdd_HHMMSS.csv")
d = df[df.track_id == TRACK_ID_TERPANJANG]          # pilih satu track yang panjang
t = d.t_epoch.values - d.t_epoch.values[0]

fs = 10.0                                            # grid seragam, sesuaikan dengan FPS efektif
tu = np.arange(0, t[-1], 1 / fs)
x = np.interp(tu, t, d.v_raw_kmh.values)             # resample ke grid seragam

filters = {
    "MA M=5":      (np.ones(5) / 5, [1.0]),
    "EMA a=0.8":   ([1 - 0.8], [1.0, -0.8]),
    "FIR Hamming": (signal.firwin(21, 1.0, window="hamming", fs=fs), [1.0]),
    "Butter ord2": signal.butter(2, 1.0, btype="low", fs=fs),
}

for name, (b, a) in filters.items():
    y = signal.lfilter(b, a, x)                      # kausal, adil untuk perbandingan real-time
    w, h = signal.freqz(b, a, worN=512, fs=fs)       # respons frekuensi
    z, p, k = signal.tf2zpk(b, a)                    # pole-zero
    print(name, "stabil:", bool(np.all(np.abs(p) < 1)))

f, Pxx = signal.welch(x, fs=fs, nperseg=128)         # spektrum sinyal mentah
```
Catatan: `filtfilt` (nol-fase) hanya untuk analisis offline dan tidak boleh dipakai sebagai pembanding performa real-time karena tidak kausal.

---

## 8. Desain Eksperimen dan Metrik

### 8.1 Ground truth
- Tandai dua garis referensi di jalan dengan jarak terukur (misal 10 m), hitung waktu tempuh dari jumlah frame pada video (`v_gt = jarak / (jumlah_frame / FPS_asli)`) untuk 20-30 kendaraan.
- Alternatif: kendaraan uji dengan speedometer GPS (pendekatan serupa dipakai pada López Zambrano & Vera Manzano, 2025).
- Tulis keterbatasannya di makalah (jumlah sampel kecil, kalibrasi manual).

### 8.2 Matriks eksperimen
| Faktor | Level |
|---|---|
| Filter | Mentah, MA (M = 3, 5, 9), EMA (tau = 0.3, 0.5, 1.0 s), FIR Hamming (N = 11, 21, 41), Butterworth (fc = 0.5, 1, 2 Hz), opsional SG |
| Kondisi lalu lintas | Lancar, padat |
| Kamera | Minimal 1 (idealnya 2) |

### 8.3 Metrik
| Metrik | Definisi |
|---|---|
| RMSE | sqrt( (1/N) * jumlah (y[n] - g[n])^2 ), g = ground truth |
| MAE | (1/N) * jumlah abs(y[n] - g[n]) |
| Variansi pada segmen kecepatan stabil | var(y) pada jendela saat kendaraan melaju konstan, dibanding var(x) |
| Delay (lag) | Pergeseran yang memaksimalkan korelasi silang antara x dan y, atau waktu respons terhadap perubahan kecepatan mendadak |
| Ripple passband / atenuasi stopband | Dari respons frekuensi filter |
| Flicker status macet | Jumlah perubahan status per 10 menit, sebelum vs sesudah filter |
| FPS efektif dan jitter | 1/mean(dt), std(dt), persen dt > 1.5 x median(dt) |

### 8.4 Hipotesis yang diuji (bukan hasil)
- H1: getaran kotak deteksi menambah noise pada x[n] yang dapat direduksi filter low-pass tanpa merusak tren kecepatan.
- H2: IIR (EMA/Butterworth) memberi delay lebih kecil per tingkat penghalusan dibanding FIR dengan orde setara.
- H3: filter menurunkan flicker status macet tanpa menunda deteksi macet secara berarti.

Hasilnya bisa saja berbeda dari hipotesis. Laporkan apa adanya.

---

## 9. Pembagian Kerja (3 Anggota)

Makalah akhir bersifat individu, jadi tiap anggota punya fokus berbeda namun memakai platform yang sama.

| Anggota | Fokus makalah individu | Materi RPS utama | Output utama |
|---|---|---|---|
| 1 | Filter kecepatan: FIR vs IIR, analisis H(z) | CPMK-2, 4, 5 | Modul filter, tabel perbandingan, integrasi |
| 2 | Preprocessing citra: CLAHE, sharpening, kernel konvolusi, FFT 2D | CPMK-1, 3, 4 | PSNR/SSIM, analisis spektrum 2D, dampak ke deteksi |
| 3 | Sampling dan FPS efektif, aliasing, dampak ke akurasi kecepatan dan deteksi | CPMK-1, 2, 3 | Statistik sampling, analisis Nyquist, pengujian laju sampling |

Bagian bersama (kelompok): dataset video, kalibrasi, logger, presentasi kelompok.

---

## 10. Struktur Makalah (Anggota 1)

1. **Abstrak** (masalah, metode, temuan utama, kata kunci)
2. **Pendahuluan**: kebutuhan estimasi kecepatan dari CCTV, masalah noise dan sampling tak seragam, tujuan, kontribusi
3. **Kajian pustaka**: estimasi kecepatan dari CCTV, tracking, penghalusan trajektori dan kecepatan, deteksi kemacetan berbasis kecepatan
4. **Dasar teori**: sinyal waktu diskrit, sampling, H(z), FIR vs IIR, kestabilan
5. **Metodologi**: sistem Sismik, akuisisi data, kalibrasi, desain filter, desain eksperimen, metrik
6. **Hasil dan pembahasan**: statistik sampling, spektrum, pole-zero, tabel metrik, plot sebelum/sesudah, pengaruh ke status macet, trade-off delay
7. **Keterbatasan**: ground truth terbatas, satu atau dua kamera, kalibrasi manual
8. **Kesimpulan dan saran**
9. **Daftar pustaka**

---

## 11. Pemetaan ke Penilaian dan Submission

| Komponen tugas | Bobot | Isi yang disiapkan |
|---|---|---|
| Presentasi kelompok | 20% | Latar belakang, arsitektur pipeline, pembagian fokus, rencana |
| Progress report individu | 20% | Hasil Tahap 1-3 (dataset, spektrum, H(z)) |
| Presentasi akhir individu | 20% | Hasil Tahap 4-5 (perbandingan filter, integrasi) |
| Makalah akhir individu | 30% | Makalah sesuai Bagian 10 |
| Bukti submission | 10% | Salah satu opsi di bawah |

**Opsi submission (cek aturan dan jadwalnya sendiri):**
- Jurnal nasional atau seminar mahasiswa yang menerima makalah topik pengolahan sinyal / sistem cerdas.
- HKI hak cipta program komputer untuk modul logger dan filter (bukti pendaftaran bisa menjadi bukti submission, pastikan sesuai ketentuan dosen).
- Seminar atau konferensi prodi. Konfirmasi ke dosen pengampu apakah bukti submission (bukan hanya acceptance) sudah memenuhi.

---

## 12. Risiko dan Mitigasi

| Risiko | Dampak | Mitigasi |
|---|---|---|
| Ground truth sulit didapat | Evaluasi lemah | Mulai dari garis referensi di video + 20-30 sampel manual, tulis keterbatasan |
| ID track berpindah (ID switch) | State filter terputus | Reset filter saat ID baru, jangan menyambung antar ID |
| Dictionary filter membesar | Memory leak | Bersihkan bersamaan reset tiap jam |
| Frame di-drop berat | Sampling tak seragam | Pakai timestamp riil, `a_n = exp(-dt/tau)`, resample untuk analisis |
| Hasil filter tidak lebih baik dari mentah | Narasi makalah goyah | Tetap sah sebagai temuan, bahas kondisi saat filter membantu atau tidak |
| Data CCTV memuat orang atau pelat nomor | Isu privasi | Jangan sebar video mentah, laporkan data teragregasi, perhatikan fitur auto-screenshot |
| Terlalu banyak fitur | Tidak selesai | Pegang prinsip: satu pertanyaan penelitian (FIR vs IIR untuk kecepatan) |

---

## 13. Checklist

- [ ] Kamera dan jarak referensi dipilih, m_per_px terdokumentasi
- [ ] Video uji lancar dan padat terkumpul
- [ ] Logger CSV berjalan stabil 30 menit
- [ ] FPS efektif dan jitter terhitung
- [ ] Spektrum x[n] terplot
- [ ] H(z), pole-zero, respons frekuensi semua filter
- [ ] Ground truth >= 20 kendaraan
- [ ] Tabel metrik (RMSE, MAE, variansi, delay)
- [ ] Filter terpilih terintegrasi, dictionary dibersihkan tiap jam
- [ ] Flicker status macet sebelum vs sesudah terukur
- [ ] Makalah selesai, semua sitasi diverifikasi
- [ ] Bukti submission siap

---

## 14. Daftar Referensi Kandidat (sudah dicari dan dicek keberadaannya)

**Penting:** semua entri di bawah benar-benar ditemukan lewat pencarian saat dokumen ini disusun. Tetap buka tautan/DOI masing-masing, cocokkan penulis, volume, dan halaman sebelum dimasukkan ke daftar pustaka. Kolom "Status" menjelaskan bagian mana yang sudah terkonfirmasi.

### A. Teori DSP (rujukan resmi RPS)
| # | Referensi | Status |
|---|---|---|
| 1 | Proakis, J. G., & Manolakis, D. K. (2014). *Digital Signal Processing* (4th ed.). Pearson Education Limited. | Tercantum di RPS. Nomor bab/halaman cek sendiri di buku |
| 2 | Oppenheim, A. V., & Schafer, R. W. (2014). *Discrete-Time Signal Processing* (3rd ed.). Pearson Education Limited. | Tercantum di RPS. Nomor bab/halaman cek sendiri |
| 3 | Hayes, M. H. (1999). *Schaum's Outline of Theory and Problems of Digital Signal Processing*. McGraw-Hill. | Tercantum di RPS |

### B. Penghalusan sinyal kecepatan dan trajektori
| # | Referensi | Status |
|---|---|---|
| 4 | Fonod, R., Cho, H., Yeo, H., & Geroliminis, N. (2025). Advanced computer vision for extracting georeferenced vehicle trajectories from drone imagery. *Transportation Research Part C: Emerging Technologies*. https://doi.org/10.1016/j.trc.2025.105205 | Judul, penulis, jurnal, dan DOI terkonfirmasi dari versi arXiv (2411.02136). Volume dan halaman: lengkapi dari halaman DOI. Relevan: kecepatan dihaluskan dengan filter Gaussian (konvolusi diskrit), galat pusat kotak deteksi sekitar 2.21 piksel, dan disarankan Kalman/RTS untuk pemrosesan lanjut |
| 5 | Savitzky, A., & Golay, M. J. E. (1964). Smoothing and differentiation of data by simplified least squares procedures. *Analytical Chemistry*, 36(8), 1627-1639. | Dikonfirmasi lewat dokumentasi yang mengutipnya (flowtracks). DOI belum dicek langsung, cek di halaman penerbit |
| 6 | Cao, R. (2024). Two step vehicle trajectory reconstruction strategy based on an improved outlier detection and data smoothing algorithm. *Proc. SPIE 13018*, 130184R. https://doi.org/10.1117/12.3024008 | Ditemukan di SPIE Digital Library (memakai filter Savitzky-Golay pada data NGSIM, jendela 11 dan 21). Cek daftar penulis lengkap di halaman DOI |

### C. Estimasi kecepatan kendaraan dari CCTV/video
| # | Referensi | Status |
|---|---|---|
| 7 | Revaud, J., & Humenberger, M. (2021). Robust automatic monocular vehicle speed estimation for traffic surveillance. *Proc. IEEE/CVF International Conference on Computer Vision (ICCV)*. | Terkonfirmasi di CVF Open Access. Halaman: lengkapi dari sumber. Relevan: akurasi estimasi sangat bergantung kualitas kalibrasi |
| 8 | Irkhami, F. H., & Yohannes, E. (2026). Vehicle speed estimation modeling using YOLOv8 and DeepSORT on road traffic videos. *JINACS* (Universitas Negeri Surabaya). https://ejournal.unesa.ac.id/index.php/jinacs/article/view/83028 | Abstrak terkonfirmasi (terbit 2026-09-25). Menyebut tidak memakai ground truth dan ada satu pencilan mendekati 200 km/h. Berguna sebagai celah penelitian. Volume/halaman: lengkapi |
| 9 | López Zambrano, F. A., & Vera Manzano, J. S. (2025). Sistema inteligente de gestión de tráfico mediante visión por computadora y Python para la identificación y estimación de velocidad vehicular. Universidad Politécnica Salesiana (Ekuador). http://dspace.ups.edu.ec/handle/123456789/31291 | Ditemukan di repositori institusi. Validasi GPS speedometer, deviasi rata-rata ±3.16 km/h, galat relatif 4.74%. Statusnya karya repositori, pertimbangkan sebagai pendukung, bukan rujukan utama |

### D. Tracking
| # | Referensi | Status |
|---|---|---|
| 10 | Zhang, Y., Sun, P., Jiang, Y., Yu, D., Weng, F., Yuan, Z., Luo, P., Liu, W., & Wang, X. (2022). ByteTrack: Multi-object tracking by associating every detection box. *Proc. ECCV 2022*. https://doi.org/10.1007/978-3-031-20047-2_1 | Terkonfirmasi (ECVA, DOI dari mlanthology). Halaman: lengkapi |
| 11 | Wojke, N., Bewley, A., & Paulus, D. (2017). Simple online and realtime tracking with a deep association metric. arXiv:1703.07402. | Terkonfirmasi di arXiv. Nama konferensi (ICIP 2017) dan halaman belum terkonfirmasi dari sumber yang kubuka, cek di IEEE Xplore sebelum menulis versi publikasi |

### E. Peningkatan kontras (CLAHE)
| # | Referensi | Status |
|---|---|---|
| 12 | Pizer, S. M., Amburn, E. P., Austin, J. D., Cromartie, R., Geselowitz, A., Greer, T., ter Haar Romeny, B., Zimmerman, J. B., & Zuiderveld, K. (1987). Adaptive histogram equalization and its variations. *Computer Vision, Graphics, and Image Processing*, 39(3), 355-368. https://doi.org/10.1016/s0734-189x(87)80186-x | Volume, nomor, halaman, dan DOI terkonfirmasi (TU/e dan CiNii) |
| 13 | Zuiderveld, K. (1994). Contrast limited adaptive histogram equalization. In P. S. Heckbert (Ed.), *Graphics Gems IV*. Academic Press. ISBN 0-12-336155-9 | Diketahui dari rujukan sekunder. Halaman bab belum terkonfirmasi, cek di buku |

### F. Deteksi kemacetan / kondisi antrean dari kecepatan
| # | Referensi | Status |
|---|---|---|
| 14 | Ugalino Jr., M. G., Florin, A. F. P., et al. (2025). Urban mobility insights from CCTV: A deep learning approach to traffic flow monitoring. *Int. Arch. Photogramm. Remote Sens. Spatial Inf. Sci.*, XLVIII-5/W4-2025, 237-244. https://doi.org/10.5194/isprs-archives-xlviii-5-w4-2025-237-2026 | Terkonfirmasi (DOAJ dan ISPRS). YOLOv8 + ByteTrack, kecepatan dan densitas, mAP50 0.89-0.91. Lengkapi daftar penulis |
| 15 | "Real-Time Detection of Vehicle Queue States in Urban Traffic Using Deep Learning." *El-Cezeri Journal of Science and Engineering*, 12(3), 356-364, 2025. https://doi.org/10.31202/ecjse.1755333 | Judul, jurnal, volume, halaman, dan DOI terkonfirmasi. **Nama penulis belum terlihat di sumber yang kubuka**, lengkapi dari halaman DOI. Relevan: klasifikasi kondisi (padat, stabil, bebas) dari rata-rata kecepatan, sejalan dengan fitur deteksi macet di Sismik |

### Cara memakai referensi ini di makalah
- Kajian pustaka: kelompokkan per subtopik (estimasi kecepatan, tracking, penghalusan, kemacetan).
- Dasar teori filter: rujuk buku RPS (#1-3) dengan nomor bab yang kamu cek sendiri.
- Celah penelitian: #7 dan #8 menunjukkan estimasi kecepatan sensitif terhadap kualitas kalibrasi dan noise. #4 memakai penghalusan tetapi tidak membandingkan FIR vs IIR secara sistematis untuk skenario CCTV real-time (klaim ini harus kamu cek ulang terhadap literatur yang kamu baca sebelum ditulis sebagai "gap").
- Cari 5-10 paper tambahan bertema serupa lewat Google Scholar, IEEE Xplore, ScienceDirect, atau SINTA. Verifikasi tiap entri satu per satu sebelum dikutip.
